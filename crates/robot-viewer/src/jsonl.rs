//! JSON Lines form of the pose frames.
//!
//! The first line is a header object, each following line is one step, and
//! the final line is a footer object with the step count.
//! Layout is fixed by `docs/decisions/0009-test-render-format.md`:
//!
//! ```text
//! {"schema":"robot-viewer.pose-frames","schema_version":1,"joints":["hip"]}
//! {"step":1,"time_ns":100000,"pelvis_position":[x,y,z],"pelvis_quaternion":[w,x,y,z],"joint_angles":[a]}
//! {"end":true,"steps":1}
//! ```
//!
//! The reader is a small std-only parser that accepts only the value shapes
//! this format writes. Keys must appear in the documented order, and numbers
//! must use JSON number syntax and be finite.
//!
//! Schema version 2 is the same format with an entity dimension
//! (`SPECS.md` Section 9.8.1 item 7,
//! `robot-sim/specs/13-multi-entity-worlds.md` Section 13.1 item 2):
//!
//! ```text
//! {"schema":"robot-viewer.pose-frames","schema_version":2,"entities":[{"name":"red","joints":["hip"]}]}
//! {"step":1,"time_ns":100000,"entities":[{"name":"red","root_position":[x,y,z],"root_quaternion":[w,x,y,z],"joint_angles":[a]}]}
//! {"end":true,"steps":1}
//! ```
//!
//! The two versions are read by separate entry points and neither accepts the
//! other: [`parse`] refuses a version 2 header and [`parse_multi`] refuses a
//! version 1 one, both by name. Reading a version 1 file as a multi-entity log
//! would have to invent the entity name that file does not record, and the
//! version 1 reader is unchanged and still reads it, so nothing is lost by
//! refusing. ADR 0009 Section 5's bounds still apply, with the entity count
//! multiplying the per-frame line length: see
//! [`MAX_ENTITIES`](crate::pose::MAX_ENTITIES).

use crate::pose::{
    self, check_entities, collect_log, malformed, multi_frame_line_limit, EntityJoints, EntityPose,
    FrameFormat, FrameStream, LineReader, MultiPoseFrame, MultiPoseLog, PoseError, PoseFrame,
    PoseLog, Record, MAX_FRAME_STEPS, MAX_HEADER_BYTES,
};
use robot_types::time::{ClockId, Timestamp};
use std::fmt::Write as _;
use std::io::{self, BufRead, Write};
use std::path::Path;

/// The `schema` value written in the header line.
pub const SCHEMA: &str = "robot-viewer.pose-frames";
/// The `schema_version` value written in the single-entity header line.
pub const SCHEMA_VERSION: u64 = 1;
/// The `schema_version` value written in the multi-entity header line.
pub const MULTI_SCHEMA_VERSION: u64 = 2;

/// Writes the header line for `joints`.
pub fn write_header<W: Write>(out: &mut W, joints: &[String]) -> io::Result<()> {
    write!(
        out,
        "{{\"schema\":\"{SCHEMA}\",\"schema_version\":{SCHEMA_VERSION},\"joints\":["
    )?;
    for (i, name) in joints.iter().enumerate() {
        if i > 0 {
            write!(out, ",")?;
        }
        write!(out, "\"{name}\"")?;
    }
    writeln!(out, "]}}")
}

/// Writes one step as a line.
pub fn write_row<W: Write>(out: &mut W, frame: &PoseFrame) -> io::Result<()> {
    write!(
        out,
        "{{\"step\":{},\"time_ns\":{},\"pelvis_position\":[{},{},{}],\"pelvis_quaternion\":[{},{},{},{}],\"joint_angles\":[",
        frame.step,
        frame.timestamp.nanos(),
        frame.pelvis_position[0],
        frame.pelvis_position[1],
        frame.pelvis_position[2],
        frame.pelvis_quaternion[0],
        frame.pelvis_quaternion[1],
        frame.pelvis_quaternion[2],
        frame.pelvis_quaternion[3],
    )?;
    for (i, angle) in frame.joint_angles.iter().enumerate() {
        if i > 0 {
            write!(out, ",")?;
        }
        write!(out, "{angle}")?;
    }
    writeln!(out, "]}}")
}

/// Writes the footer line with the total step count.
pub fn write_footer<W: Write>(out: &mut W, steps: u64) -> io::Result<()> {
    writeln!(out, "{{\"end\":true,\"steps\":{steps}}}")
}

/// A parsed JSON value, limited to what this format uses.
#[derive(Debug, PartialEq)]
enum Value<'a> {
    Bool(bool),
    Number(f64, &'a str),
    Text(&'a str),
    Array(Vec<Value<'a>>),
    Object(Vec<(&'a str, Value<'a>)>),
}

/// Deepest nesting a line may use. The format needs two levels (an object
/// holding arrays); anything deeper is rejected before the recursion grows.
const MAX_DEPTH: usize = 8;

/// A cursor over one line.
struct Cursor<'a> {
    text: &'a str,
    pos: usize,
    line: usize,
    depth: usize,
}

impl<'a> Cursor<'a> {
    fn peek(&self) -> Option<u8> {
        self.text.as_bytes().get(self.pos).copied()
    }

    /// Counts one more open container, failing past [`MAX_DEPTH`].
    fn enter(&mut self) -> Result<(), PoseError> {
        if self.depth == MAX_DEPTH {
            return Err(malformed(
                self.line,
                format!("nesting is deeper than {MAX_DEPTH} levels"),
            ));
        }
        self.depth += 1;
        Ok(())
    }

    fn expect(&mut self, byte: u8) -> Result<(), PoseError> {
        if self.peek() == Some(byte) {
            self.pos += 1;
            Ok(())
        } else {
            Err(malformed(self.line, format!("expected {:?}", byte as char)))
        }
    }

    /// Reads a string with no escapes. Escapes are rejected, since joint names
    /// and keys never need them.
    fn string(&mut self) -> Result<&'a str, PoseError> {
        self.expect(b'"')?;
        let start = self.pos;
        while let Some(b) = self.peek() {
            match b {
                b'"' => {
                    let s = &self.text[start..self.pos];
                    self.pos += 1;
                    return Ok(s);
                }
                b'\\' => return Err(malformed(self.line, "escape sequences are not allowed")),
                _ => self.pos += 1,
            }
        }
        Err(malformed(self.line, "unterminated string"))
    }

    /// Reads a JSON number token and requires it to be finite.
    fn number(&mut self) -> Result<(f64, &'a str), PoseError> {
        let start = self.pos;
        while let Some(b) = self.peek() {
            if b.is_ascii_digit() || matches!(b, b'+' | b'-' | b'.' | b'e' | b'E') {
                self.pos += 1;
            } else {
                break;
            }
        }
        let token = &self.text[start..self.pos];
        if !is_json_number(token) {
            return Err(malformed(self.line, "invalid JSON number"));
        }
        Ok((pose::parse_float(token, self.line)?, token))
    }

    fn value(&mut self) -> Result<Value<'a>, PoseError> {
        match self.peek() {
            Some(b'"') => Ok(Value::Text(self.string()?)),
            Some(b'[') => {
                self.enter()?;
                self.pos += 1;
                let mut items = Vec::new();
                if self.peek() == Some(b']') {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(Value::Array(items));
                }
                loop {
                    items.push(self.value()?);
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b']') => {
                            self.pos += 1;
                            self.depth -= 1;
                            return Ok(Value::Array(items));
                        }
                        _ => return Err(malformed(self.line, "expected ',' or ']'")),
                    }
                }
            }
            Some(b'{') => {
                self.enter()?;
                self.pos += 1;
                let mut members = Vec::new();
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(Value::Object(members));
                }
                loop {
                    let key = self.string()?;
                    self.expect(b':')?;
                    members.push((key, self.value()?));
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b'}') => {
                            self.pos += 1;
                            self.depth -= 1;
                            return Ok(Value::Object(members));
                        }
                        _ => return Err(malformed(self.line, "expected ',' or '}'")),
                    }
                }
            }
            Some(b't') => {
                if self.text[self.pos..].starts_with("true") {
                    self.pos += 4;
                    Ok(Value::Bool(true))
                } else {
                    Err(malformed(self.line, "expected 'true'"))
                }
            }
            Some(b'f') => {
                if self.text[self.pos..].starts_with("false") {
                    self.pos += 5;
                    Ok(Value::Bool(false))
                } else {
                    Err(malformed(self.line, "expected 'false'"))
                }
            }
            Some(_) => {
                let (number, token) = self.number()?;
                Ok(Value::Number(number, token))
            }
            None => Err(malformed(self.line, "unexpected end of line")),
        }
    }
}

/// Returns whether `token` follows the JSON number grammar from RFC 8259.
fn is_json_number(token: &str) -> bool {
    let bytes = token.as_bytes();
    let mut pos = 0;

    if bytes.get(pos) == Some(&b'-') {
        pos += 1;
    }

    match bytes.get(pos) {
        Some(b'0') => pos += 1,
        Some(b'1'..=b'9') => {
            pos += 1;
            while bytes.get(pos).is_some_and(u8::is_ascii_digit) {
                pos += 1;
            }
        }
        _ => return false,
    }

    if bytes.get(pos) == Some(&b'.') {
        pos += 1;
        let fraction_start = pos;
        while bytes.get(pos).is_some_and(u8::is_ascii_digit) {
            pos += 1;
        }
        if pos == fraction_start {
            return false;
        }
    }

    if matches!(bytes.get(pos), Some(b'e' | b'E')) {
        pos += 1;
        if matches!(bytes.get(pos), Some(b'+' | b'-')) {
            pos += 1;
        }
        let exponent_start = pos;
        while bytes.get(pos).is_some_and(u8::is_ascii_digit) {
            pos += 1;
        }
        if pos == exponent_start {
            return false;
        }
    }

    pos == bytes.len()
}

/// Parses one whole line into a value, rejecting trailing bytes.
fn parse_line(text: &str, line: usize) -> Result<Value<'_>, PoseError> {
    let mut cursor = Cursor {
        text,
        pos: 0,
        line,
        depth: 0,
    };
    let value = cursor.value()?;
    if cursor.pos != text.len() {
        return Err(malformed(line, "trailing characters after value"));
    }
    Ok(value)
}

/// Returns the members of an object whose keys are exactly `keys`, in order.
fn members<'v, 'a>(
    value: &'v Value<'a>,
    keys: &[&str],
    line: usize,
) -> Result<&'v [(&'a str, Value<'a>)], PoseError> {
    let Value::Object(members) = value else {
        return Err(malformed(line, "expected an object"));
    };
    let found: Vec<&str> = members.iter().map(|(k, _)| *k).collect();
    if found != keys {
        return Err(malformed(
            line,
            format!("keys {found:?} do not match the expected {keys:?}"),
        ));
    }
    Ok(members)
}

fn number_array(value: &Value<'_>, len: usize, line: usize) -> Result<Vec<f64>, PoseError> {
    let Value::Array(items) = value else {
        return Err(malformed(line, "expected an array of numbers"));
    };
    if items.len() != len {
        return Err(malformed(
            line,
            format!("array has {} entries, expected {len}", items.len()),
        ));
    }
    items
        .iter()
        .map(|item| match item {
            Value::Number(n, _) => Ok(*n),
            _ => Err(malformed(line, "array entry is not a number")),
        })
        .collect()
}

fn unsigned(value: &Value<'_>, line: usize) -> Result<u64, PoseError> {
    match value {
        Value::Number(_, token) => parse_json_unsigned(token, line),
        _ => Err(malformed(line, "expected a non-negative integer")),
    }
}

fn parse_json_unsigned(token: &str, line: usize) -> Result<u64, PoseError> {
    if token.is_empty() || !token.bytes().all(|b| b.is_ascii_digit()) {
        return Err(malformed(line, "expected unsigned integer"));
    }
    if token.len() > 1 && token.starts_with('0') {
        return Err(malformed(line, "leading zero"));
    }
    token
        .parse::<u64>()
        .map_err(|_| malformed(line, "integer out of range"))
}

/// The JSON Lines line rules, applied by the shared streaming reader in [`pose`].
pub(crate) struct Jsonl;

const STEP_KEYS: [&str; 5] = [
    "step",
    "time_ns",
    "pelvis_position",
    "pelvis_quaternion",
    "joint_angles",
];

impl FrameFormat for Jsonl {
    fn open<R: BufRead>(lines: &mut LineReader<R>) -> Result<Vec<String>, PoseError> {
        let (header_line, header_text) = lines
            .next_line()?
            .ok_or_else(|| malformed(1, "missing header line"))?;
        let header = parse_line(header_text, header_line)?;
        let header_members = members(
            &header,
            &["schema", "schema_version", "joints"],
            header_line,
        )?;
        let Value::Text(schema) = header_members[0].1 else {
            return Err(malformed(header_line, "schema is not a string"));
        };
        if schema != SCHEMA {
            return Err(malformed(
                header_line,
                format!("schema {schema:?} is not {SCHEMA:?}"),
            ));
        }
        let version = unsigned(&header_members[1].1, header_line)?;
        if version != SCHEMA_VERSION {
            return Err(malformed(
                header_line,
                format!("schema_version {version} is not {SCHEMA_VERSION}"),
            ));
        }
        let Value::Array(names) = &header_members[2].1 else {
            return Err(malformed(header_line, "joints is not an array"));
        };
        let mut joints = Vec::with_capacity(names.len());
        for name in names {
            let Value::Text(name) = name else {
                return Err(malformed(header_line, "joint name is not a string"));
            };
            if !pose::is_valid_joint_name(name) {
                return Err(malformed(
                    header_line,
                    format!("invalid joint name {name:?}"),
                ));
            }
            joints.push((*name).to_owned());
        }
        Ok(joints)
    }

    fn decode(line: usize, text: &str, joints: &[String]) -> Result<Record, PoseError> {
        let value = parse_line(text, line)?;
        let Value::Object(ref members_list) = value else {
            return Err(malformed(line, "expected an object"));
        };
        let first_key = members_list.first().map(|(k, _)| *k);
        if first_key == Some("end") {
            let footer_members = members(&value, &["end", "steps"], line)?;
            let Value::Bool(end_flag) = footer_members[0].1 else {
                return Err(malformed(line, "end is not a boolean"));
            };
            if !end_flag {
                return Err(malformed(line, "end must be true"));
            }
            return Ok(Record::Footer(unsigned(&footer_members[1].1, line)?));
        }

        let fields = members(&value, &STEP_KEYS, line)?;
        let step = unsigned(&fields[0].1, line)?;
        let time = unsigned(&fields[1].1, line)?;
        let time_ns = i64::try_from(time).map_err(|_| malformed(line, "time_ns out of range"))?;
        let position = number_array(&fields[2].1, 3, line)?;
        let quaternion = number_array(&fields[3].1, 4, line)?;
        let angles = number_array(&fields[4].1, joints.len(), line)?;
        Ok(Record::Frame(PoseFrame {
            step,
            timestamp: Timestamp::sampling(time_ns, ClockId::Simulation),
            pelvis_position: [position[0], position[1], position[2]],
            pelvis_quaternion: [quaternion[0], quaternion[1], quaternion[2], quaternion[3]],
            joint_angles: angles,
        }))
    }
}

/// Parses JSON Lines text written by [`write_header`], [`write_row`], and [`write_footer`].
///
/// Rejects a missing final newline, a header with the wrong schema or version,
/// any object whose keys differ from the documented ones or are out of order,
/// any wrong array length, any non-finite number, steps that are not 1, 2, 3, ...,
/// times that are not strictly increasing, a missing or mismatched end footer,
/// or any trailing records after the footer. Nothing is returned unless every
/// line passes.
pub fn parse(text: &str) -> Result<PoseLog, PoseError> {
    collect_log(FrameStream::<&[u8], Jsonl>::open(text.as_bytes(), None)?)
}

/// Reads and parses a JSON Lines file. The whole file is read before parsing.
pub fn read_file(path: &Path) -> Result<PoseLog, PoseError> {
    let text = std::fs::read_to_string(path).map_err(|source| PoseError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    parse(&text)
}

/// Encodes a whole multi-entity log: the version 2 header, one line per step
/// and the end footer.
///
/// The streaming [`FrameDump`](crate::pose::FrameDump) is typed to the
/// single-entity [`PoseFrame`] and keeps writing version 1 into `frames.csv`,
/// `frames.jsonl` and the per-step SVGs; the multi-entity log is encoded and
/// read whole, so the cross-line rules are applied here rather than by
/// [`FrameStream`].
///
/// # Errors
///
/// Returns [`PoseError::NoEntities`], [`PoseError::TooManyEntities`],
/// [`PoseError::DuplicateEntity`], [`PoseError::InvalidEntityName`],
/// [`PoseError::InvalidJointName`] or [`PoseError::TooManyJoints`] for a
/// declaration the format cannot hold, [`PoseError::HeaderTooLong`] for a
/// header past the 64 KiB bound, [`PoseError::TooManySteps`] past the
/// 999 999-step cap of ADR 0009 Section 5, [`PoseError::OutOfSequence`] or
/// [`PoseError::TimeNotIncreasing`] for frames out of order, and whatever
/// [`MultiPoseFrame::validate`] refuses. Nothing is returned partially encoded.
pub fn encode_multi(log: &MultiPoseLog) -> Result<String, PoseError> {
    check_entities(&log.entities)?;
    let mut header = String::new();
    write_multi_header(&mut header, &log.entities);
    if header.len() > MAX_HEADER_BYTES {
        return Err(PoseError::HeaderTooLong {
            format: "JSON Lines",
            found: header.len(),
            limit: MAX_HEADER_BYTES,
        });
    }
    let mut previous: Option<i64> = None;
    for (index, frame) in log.frames.iter().enumerate() {
        let expected = index as u64 + 1;
        if frame.step > MAX_FRAME_STEPS {
            return Err(PoseError::TooManySteps {
                step: frame.step,
                limit: MAX_FRAME_STEPS,
            });
        }
        if frame.step != expected {
            return Err(PoseError::OutOfSequence {
                expected,
                found: frame.step,
            });
        }
        frame.validate(&log.entities)?;
        let nanos = frame.timestamp.nanos();
        if previous.is_some_and(|prev| nanos <= prev) {
            return Err(PoseError::TimeNotIncreasing {
                step: frame.step,
                previous: previous.unwrap_or_default(),
                found: nanos,
            });
        }
        previous = Some(nanos);
    }
    let mut out = header;
    for frame in &log.frames {
        write_multi_row(&mut out, frame);
    }
    let _ = writeln!(out, "{{\"end\":true,\"steps\":{}}}", log.frames.len());
    Ok(out)
}

/// Writes the version 2 header line for `entities`.
fn write_multi_header(out: &mut String, entities: &[EntityJoints]) {
    let _ = write!(
        out,
        "{{\"schema\":\"{SCHEMA}\",\"schema_version\":{MULTI_SCHEMA_VERSION},\"entities\":["
    );
    for (i, entity) in entities.iter().enumerate() {
        if i > 0 {
            let _ = write!(out, ",");
        }
        let _ = write!(out, "{{\"name\":\"{}\",\"joints\":[", entity.name);
        for (j, name) in entity.joints.iter().enumerate() {
            if j > 0 {
                let _ = write!(out, ",");
            }
            let _ = write!(out, "\"{name}\"");
        }
        let _ = write!(out, "]}}");
    }
    let _ = writeln!(out, "]}}");
}

/// Writes one multi-entity step as a line.
fn write_multi_row(out: &mut String, frame: &MultiPoseFrame) {
    let _ = write!(
        out,
        "{{\"step\":{},\"time_ns\":{},\"entities\":[",
        frame.step,
        frame.timestamp.nanos()
    );
    for (i, entity) in frame.entities.iter().enumerate() {
        if i > 0 {
            let _ = write!(out, ",");
        }
        let _ = write!(
            out,
            "{{\"name\":\"{}\",\"root_position\":[{},{},{}],\"root_quaternion\":[{},{},{},{}],\"joint_angles\":[",
            entity.name,
            entity.root_position[0],
            entity.root_position[1],
            entity.root_position[2],
            entity.root_quaternion[0],
            entity.root_quaternion[1],
            entity.root_quaternion[2],
            entity.root_quaternion[3],
        );
        for (j, angle) in entity.joint_angles.iter().enumerate() {
            if j > 0 {
                let _ = write!(out, ",");
            }
            let _ = write!(out, "{angle}");
        }
        let _ = write!(out, "]}}");
    }
    let _ = writeln!(out, "]}}");
}

const MULTI_ENTITY_KEYS: [&str; 4] = ["name", "root_position", "root_quaternion", "joint_angles"];

/// Reads the version 2 header line and the entity declaration it carries.
fn multi_header<R: BufRead>(lines: &mut LineReader<R>) -> Result<Vec<EntityJoints>, PoseError> {
    let (line, text) = lines
        .next_line()?
        .ok_or_else(|| malformed(1, "missing header line"))?;
    let header = parse_line(text, line)?;
    // The version is read before the key set, so a version 1 header is refused
    // for being version 1 rather than for lacking an `entities` key.
    let Value::Object(found) = &header else {
        return Err(malformed(line, "expected an object"));
    };
    if let Some((key, value)) = found.get(1) {
        if *key == "schema_version" {
            let version = unsigned(value, line)?;
            if version != MULTI_SCHEMA_VERSION {
                return Err(malformed(
                    line,
                    format!("schema_version {version} is not {MULTI_SCHEMA_VERSION}; a version {SCHEMA_VERSION} file has no entity dimension and is read by `parse`"),
                ));
            }
        }
    }
    let fields = members(&header, &["schema", "schema_version", "entities"], line)?;
    let Value::Text(schema) = fields[0].1 else {
        return Err(malformed(line, "schema is not a string"));
    };
    if schema != SCHEMA {
        return Err(malformed(
            line,
            format!("schema {schema:?} is not {SCHEMA:?}"),
        ));
    }
    let Value::Array(declared) = &fields[2].1 else {
        return Err(malformed(line, "entities is not an array"));
    };
    let mut entities = Vec::with_capacity(declared.len());
    for entity in declared {
        let fields = members(entity, &["name", "joints"], line)?;
        let Value::Text(name) = fields[0].1 else {
            return Err(malformed(line, "entity name is not a string"));
        };
        let Value::Array(names) = &fields[1].1 else {
            return Err(malformed(line, "joints is not an array"));
        };
        let mut joints = Vec::with_capacity(names.len());
        for name in names {
            let Value::Text(name) = name else {
                return Err(malformed(line, "joint name is not a string"));
            };
            joints.push((*name).to_owned());
        }
        entities.push(EntityJoints {
            name: name.to_owned(),
            joints,
        });
    }
    check_entities(&entities).map_err(|e| malformed(line, e.to_string()))?;
    Ok(entities)
}

/// Decodes one multi-entity step line, or the end footer.
fn decode_multi(
    line: usize,
    text: &str,
    entities: &[EntityJoints],
) -> Result<Option<MultiPoseFrame>, PoseError> {
    let value = parse_line(text, line)?;
    let Value::Object(ref found) = value else {
        return Err(malformed(line, "expected an object"));
    };
    if found.first().map(|(k, _)| *k) == Some("end") {
        let footer = members(&value, &["end", "steps"], line)?;
        let Value::Bool(end_flag) = footer[0].1 else {
            return Err(malformed(line, "end is not a boolean"));
        };
        if !end_flag {
            return Err(malformed(line, "end must be true"));
        }
        return Ok(None);
    }
    let fields = members(&value, &["step", "time_ns", "entities"], line)?;
    let step = unsigned(&fields[0].1, line)?;
    let time = unsigned(&fields[1].1, line)?;
    let time_ns = i64::try_from(time).map_err(|_| malformed(line, "time_ns out of range"))?;
    let Value::Array(items) = &fields[2].1 else {
        return Err(malformed(line, "entities is not an array"));
    };
    if items.len() != entities.len() {
        return Err(malformed(
            line,
            format!(
                "frame holds {} entities, the header declares {}",
                items.len(),
                entities.len()
            ),
        ));
    }
    let mut poses = Vec::with_capacity(items.len());
    for (item, declared) in items.iter().zip(entities) {
        let fields = members(item, &MULTI_ENTITY_KEYS, line)?;
        let Value::Text(name) = fields[0].1 else {
            return Err(malformed(line, "entity name is not a string"));
        };
        let position = number_array(&fields[1].1, 3, line)?;
        let quaternion = number_array(&fields[2].1, 4, line)?;
        let angles = number_array(&fields[3].1, declared.joints.len(), line)?;
        poses.push(EntityPose {
            name: name.to_owned(),
            root_position: [position[0], position[1], position[2]],
            root_quaternion: [quaternion[0], quaternion[1], quaternion[2], quaternion[3]],
            joint_angles: angles,
        });
    }
    Ok(Some(MultiPoseFrame {
        step,
        timestamp: Timestamp::sampling(time_ns, ClockId::Simulation),
        entities: poses,
    }))
}

/// Parses multi-entity JSON Lines text written by [`encode_multi`].
///
/// Applies the same rules as [`parse`] with the entity dimension added: the
/// header must declare version [`MULTI_SCHEMA_VERSION`] and a declaration
/// [`check_entities`](crate::pose::check_entities) accepts, every frame must
/// hold exactly the declared entities in the declared order, each with one
/// angle per declared joint, steps must be 1, 2, 3, ..., times strictly
/// increasing, and the end footer must be present, last and agree with the
/// step count. A frame line longer than the entity-dimensioned bound of
/// ADR 0009 Section 5 is rejected before it is buffered in full. Nothing is
/// returned unless every line passes.
pub fn parse_multi(text: &str) -> Result<MultiPoseLog, PoseError> {
    let mut lines = LineReader::new(text.as_bytes(), None);
    let entities = multi_header(&mut lines)?;
    lines.set_limit(multi_frame_line_limit(&entities));
    let mut frames: Vec<MultiPoseFrame> = Vec::new();
    let mut footer: Option<(usize, u64)> = None;
    let mut previous: Option<i64> = None;
    while let Some((line, text)) = lines.next_line()? {
        if footer.is_some() {
            return Err(malformed(line, "extra record after end footer"));
        }
        let Some(frame) = decode_multi(line, text, &entities)? else {
            let value = parse_line(text, line)?;
            let fields = members(&value, &["end", "steps"], line)?;
            footer = Some((line, unsigned(&fields[1].1, line)?));
            continue;
        };
        frame
            .validate(&entities)
            .map_err(|e| malformed(line, e.to_string()))?;
        let expected = frames.len() as u64 + 1;
        if frame.step != expected {
            return Err(malformed(
                line,
                format!("step {} out of sequence, expected {expected}", frame.step),
            ));
        }
        let nanos = frame.timestamp.nanos();
        if previous.is_some_and(|prev| nanos <= prev) {
            return Err(malformed(line, "time_ns is not strictly increasing"));
        }
        previous = Some(nanos);
        frames.push(frame);
    }
    let Some((footer_line, footer_steps)) = footer else {
        return Err(malformed(0, "missing end footer"));
    };
    if footer_steps != frames.len() as u64 {
        return Err(malformed(
            footer_line,
            format!(
                "footer declares {footer_steps} steps, found {}",
                frames.len()
            ),
        ));
    }
    Ok(MultiPoseLog { entities, frames })
}

/// Reads and parses a multi-entity JSON Lines file. The whole file is read
/// before parsing.
pub fn read_multi_file(path: &Path) -> Result<MultiPoseLog, PoseError> {
    let text = std::fs::read_to_string(path).map_err(|source| PoseError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    parse_multi(&text)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn joints() -> Vec<String> {
        vec!["hip".to_owned(), "knee".to_owned()]
    }

    fn frame(step: u64) -> PoseFrame {
        PoseFrame {
            step,
            timestamp: Timestamp::sampling(step as i64 * 100_000, ClockId::Simulation),
            pelvis_position: [0.0, 0.0, 0.79],
            pelvis_quaternion: [1.0, 0.0, 0.0, 0.0],
            joint_angles: vec![0.01, -0.25],
        }
    }

    fn encode(frames: &[PoseFrame]) -> String {
        let mut out = Vec::new();
        write_header(&mut out, &joints()).unwrap();
        for f in frames {
            write_row(&mut out, f).unwrap();
        }
        write_footer(&mut out, frames.len() as u64).unwrap();
        String::from_utf8(out).unwrap()
    }

    #[test]
    fn header_line_is_the_documented_one() {
        let text = encode(&[]);
        assert_eq!(
            text,
            "{\"schema\":\"robot-viewer.pose-frames\",\"schema_version\":1,\"joints\":[\"hip\",\"knee\"]}\n{\"end\":true,\"steps\":0}\n"
        );
    }

    #[test]
    fn round_trips_exactly() {
        let frames = vec![frame(1), frame(2), frame(3)];
        let log = parse(&encode(&frames)).unwrap();
        assert_eq!(log.joints, joints());
        assert_eq!(log.frames, frames);
    }

    #[test]
    fn rejects_a_wrong_schema_name() {
        let text = encode(&[frame(1)]).replace("robot-viewer.pose-frames", "other");
        assert!(matches!(
            parse(&text),
            Err(PoseError::Malformed { line: 1, .. })
        ));
    }

    #[test]
    fn rejects_a_wrong_schema_version() {
        let text = encode(&[frame(1)]).replace("\"schema_version\":1", "\"schema_version\":2");
        assert!(matches!(
            parse(&text),
            Err(PoseError::Malformed { line: 1, .. })
        ));
    }

    #[test]
    fn rejects_nesting_past_the_depth_limit_without_recursing_further() {
        let deep = format!("{}{}", "[".repeat(MAX_DEPTH + 1), "]".repeat(MAX_DEPTH + 1));
        assert!(matches!(
            parse_line(&deep, 4),
            Err(PoseError::Malformed { line: 4, .. })
        ));
        let at_limit = format!("{}{}", "[".repeat(MAX_DEPTH), "]".repeat(MAX_DEPTH));
        assert!(parse_line(&at_limit, 4).is_ok());
    }

    #[test]
    fn rejects_a_truncated_line_without_partial_load() {
        let text = encode(&[frame(1), frame(2)]);
        let cut = &text[..text.len() - 5];
        assert!(parse(cut).is_err());
    }

    #[test]
    fn rejects_a_line_boundary_truncation_missing_footer() {
        let text = encode(&[frame(1), frame(2)]);
        let lines: Vec<&str> = text.lines().collect();
        let cut = lines[..lines.len() - 1].join("\n") + "\n";
        assert!(matches!(
            parse(&cut),
            Err(PoseError::Malformed { line: 0, reason }) if reason.contains("missing end footer")
        ));
    }

    #[test]
    fn rejects_a_footer_with_wrong_step_count() {
        let text = encode(&[frame(1), frame(2)]).replace("\"steps\":2", "\"steps\":3");
        assert!(matches!(
            parse(&text),
            Err(PoseError::Malformed { line: 4, .. })
        ));
    }

    #[test]
    fn rejects_extra_records_after_footer() {
        let mut text = encode(&[frame(1)]);
        text.push_str("{\"step\":2,\"time_ns\":200000,\"pelvis_position\":[0.0,0.0,0.79],\"pelvis_quaternion\":[1.0,0.0,0.0,0.0],\"joint_angles\":[0.01,-0.25]}\n");
        assert!(matches!(
            parse(&text),
            Err(PoseError::Malformed { line: 4, .. })
        ));
    }

    #[test]
    fn rejects_a_missing_final_newline() {
        let text = encode(&[frame(1)]);
        assert!(parse(&text[..text.len() - 1]).is_err());
    }

    #[test]
    fn rejects_reordered_keys() {
        let text = encode(&[frame(1)]).replace(
            "\"step\":1,\"time_ns\"",
            "\"time_ns\":100000,\"step\":1,\"x\"",
        );
        assert!(matches!(
            parse(&text),
            Err(PoseError::Malformed { line: 2, .. })
        ));
    }

    #[test]
    fn rejects_an_angle_count_that_disagrees_with_the_header() {
        let text = encode(&[frame(1)]).replace("[0.01,-0.25]", "[0.01]");
        assert!(matches!(
            parse(&text),
            Err(PoseError::Malformed { line: 2, .. })
        ));
    }

    #[test]
    fn rejects_nan_and_infinity() {
        let good = encode(&[frame(1)]);
        assert!(parse(&good.replace("0.79", "NaN")).is_err());
        assert!(parse(&good.replace("0.79", "Infinity")).is_err());
    }

    #[test]
    fn rejects_non_json_number_syntax() {
        let good = encode(&[frame(1)]);
        for invalid in ["01.5", "+1", ".5", "1."] {
            assert!(
                parse(&good.replace("0.79", invalid)).is_err(),
                "accepted invalid JSON number {invalid:?}"
            );
        }
    }

    #[test]
    fn accepts_json_exponent_number_syntax() {
        let good = encode(&[frame(1)]);
        for exponent in ["7.9e-1", "7.9E-1"] {
            let parsed = parse(&good.replace("0.79", exponent)).unwrap();
            assert_eq!(parsed.frames[0].pelvis_position[2], 0.79);
        }
    }

    #[test]
    fn rejects_a_skipped_step() {
        let text = encode(&[frame(1), frame(3)]);
        assert!(matches!(
            parse(&text),
            Err(PoseError::Malformed { line: 3, .. })
        ));
    }

    #[test]
    fn rejects_trailing_bytes_after_a_row() {
        let good = encode(&[frame(1)]);
        let text = good.replace("{\"end\":true", "x{\"end\":true");
        assert!(matches!(
            parse(&text),
            Err(PoseError::Malformed { line: 3, .. })
        ));
    }

    #[test]
    fn rejects_leading_zero_integers() {
        let good = encode(&[frame(1)]);
        assert!(parse(&good.replace("\"step\":1", "\"step\":01")).is_err());
        assert!(parse(&good.replace("\"time_ns\":100000", "\"time_ns\":0100000")).is_err());
        assert!(parse(&good.replace("\"schema_version\":1", "\"schema_version\":01")).is_err());
        assert!(parse(&good.replace("\"steps\":1", "\"steps\":01")).is_err());
    }

    #[test]
    fn accepts_zero_footer() {
        let text = "{\"schema\":\"robot-viewer.pose-frames\",\"schema_version\":1,\"joints\":[]}\n{\"end\":true,\"steps\":0}\n";
        assert!(parse(text).is_ok());
    }
    fn two_entities() -> Vec<EntityJoints> {
        vec![
            EntityJoints {
                name: "red".to_owned(),
                joints: vec!["hip".to_owned(), "knee".to_owned()],
            },
            EntityJoints {
                name: "blue".to_owned(),
                joints: vec!["hip".to_owned()],
            },
        ]
    }

    fn multi_frame(step: u64) -> MultiPoseFrame {
        MultiPoseFrame {
            step,
            timestamp: Timestamp::sampling(step as i64 * 100_000, ClockId::Simulation),
            entities: vec![
                EntityPose {
                    name: "red".to_owned(),
                    root_position: [0.0, 0.0, 0.79],
                    root_quaternion: [1.0, 0.0, 0.0, 0.0],
                    joint_angles: vec![0.01, -0.25],
                },
                EntityPose {
                    name: "blue".to_owned(),
                    root_position: [1.5, 0.0, 0.78],
                    root_quaternion: [0.0, 0.0, 0.0, 1.0],
                    joint_angles: vec![0.5],
                },
            ],
        }
    }

    fn multi_log(steps: u64) -> MultiPoseLog {
        MultiPoseLog {
            entities: two_entities(),
            frames: (1..=steps).map(multi_frame).collect(),
        }
    }

    #[test]
    fn the_multi_entity_header_line_is_the_documented_one() {
        let text = encode_multi(&multi_log(0)).unwrap();
        assert_eq!(
            text,
            "{\"schema\":\"robot-viewer.pose-frames\",\"schema_version\":2,\"entities\":[{\"name\":\"red\",\"joints\":[\"hip\",\"knee\"]},{\"name\":\"blue\",\"joints\":[\"hip\"]}]}\n{\"end\":true,\"steps\":0}\n"
        );
    }

    #[test]
    fn a_two_entity_log_round_trips_exactly() {
        let log = multi_log(3);
        let read = parse_multi(&encode_multi(&log).unwrap()).unwrap();
        assert_eq!(read.entities, log.entities);
        assert_eq!(read.frames, log.frames);
        // Per entity, the trajectory that was written, bit for bit.
        for (frame, original) in read.frames.iter().zip(&log.frames) {
            for (pose, was) in frame.entities.iter().zip(&original.entities) {
                assert_eq!(pose.name, was.name);
                for (read, was) in pose.root_position.iter().zip(&was.root_position) {
                    assert_eq!(read.to_bits(), was.to_bits());
                }
                for (read, was) in pose.joint_angles.iter().zip(&was.joint_angles) {
                    assert_eq!(read.to_bits(), was.to_bits());
                }
            }
        }
        // The two entities are distinct trajectories, not one shared one.
        assert_ne!(
            read.frames[0].entities[0].root_position,
            read.frames[0].entities[1].root_position
        );
    }

    #[test]
    fn the_multi_entity_reader_refuses_a_version_1_header_by_name() {
        let single = encode(&[frame(1)]);
        assert!(matches!(
            parse_multi(&single),
            Err(PoseError::Malformed { line: 1, reason }) if reason.contains("is not 2")
        ));
    }

    #[test]
    fn the_single_entity_reader_refuses_a_version_2_header() {
        let multi = encode_multi(&multi_log(1)).unwrap();
        assert!(matches!(
            parse(&multi),
            Err(PoseError::Malformed { line: 1, .. })
        ));
    }

    #[test]
    fn a_frame_that_reorders_the_entities_is_refused_by_name() {
        let text = encode_multi(&multi_log(1)).unwrap();
        let swapped = text.replacen(
            "\"name\":\"red\",\"root_position\"",
            "\"name\":\"blue\",\"root_position\"",
            1,
        );
        assert!(matches!(
            parse_multi(&swapped),
            Err(PoseError::Malformed { line: 2, reason })
                if reason.contains("names entity \"blue\" at position 0")
        ));
    }

    #[test]
    fn a_frame_that_drops_an_entity_is_refused() {
        let text = encode_multi(&multi_log(1)).unwrap();
        let cut = text.replace(
            ",{\"name\":\"blue\",\"root_position\":[1.5,0,0.78],\"root_quaternion\":[0,0,0,1],\"joint_angles\":[0.5]}",
            "",
        );
        assert!(matches!(
            parse_multi(&cut),
            Err(PoseError::Malformed { line: 2, reason })
                if reason.contains("frame holds 1 entities, the header declares 2")
        ));
    }

    #[test]
    fn an_angle_count_that_disagrees_with_an_entitys_declaration_is_refused() {
        let text = encode_multi(&multi_log(1)).unwrap();
        let bad = text.replace("\"joint_angles\":[0.01,-0.25]", "\"joint_angles\":[0.01]");
        assert!(matches!(
            parse_multi(&bad),
            Err(PoseError::Malformed { line: 2, .. })
        ));
    }

    #[test]
    fn a_duplicate_entity_name_in_the_header_is_refused_by_name() {
        let text = encode_multi(&multi_log(1)).unwrap();
        let bad = text.replacen(
            "\"name\":\"blue\",\"joints\"",
            "\"name\":\"red\",\"joints\"",
            1,
        );
        assert!(matches!(
            parse_multi(&bad),
            Err(PoseError::Malformed { line: 1, reason })
                if reason.contains("both named red")
        ));
    }

    #[test]
    fn encode_multi_refuses_a_duplicate_entity_name_by_name() {
        let mut log = multi_log(1);
        log.entities[1].name = "red".to_owned();
        log.frames[0].entities[1].name = "red".to_owned();
        assert!(matches!(
            encode_multi(&log),
            Err(PoseError::DuplicateEntity { name }) if name == "red"
        ));
    }

    #[test]
    fn encode_multi_refuses_more_entities_than_a_frame_line_allows() {
        let log = MultiPoseLog {
            entities: (0..=crate::pose::MAX_ENTITIES)
                .map(|i| EntityJoints {
                    name: format!("e{i}"),
                    joints: vec!["hip".to_owned()],
                })
                .collect(),
            frames: Vec::new(),
        };
        assert!(matches!(
            encode_multi(&log),
            Err(PoseError::TooManyEntities { limit, .. }) if limit == crate::pose::MAX_ENTITIES
        ));
    }

    #[test]
    fn encode_multi_refuses_a_log_with_no_entities() {
        let log = MultiPoseLog {
            entities: Vec::new(),
            frames: Vec::new(),
        };
        assert!(matches!(encode_multi(&log), Err(PoseError::NoEntities)));
    }

    #[test]
    fn a_multi_entity_frame_line_past_the_entity_bound_is_refused_before_it_is_buffered() {
        let text = encode_multi(&multi_log(1)).unwrap();
        let limit = multi_frame_line_limit(&two_entities());
        let padding = "0".repeat(limit);
        let bad = text.replace(
            "\"joint_angles\":[0.5]",
            &format!("\"joint_angles\":[0.{padding}5]"),
        );
        assert!(bad.lines().any(|l| l.len() > limit));
        assert!(matches!(
            parse_multi(&bad),
            Err(PoseError::Malformed { reason, .. }) if reason.contains("longer than")
        ));
    }

    #[test]
    fn a_multi_entity_log_rejects_a_missing_footer_and_extra_records() {
        let text = encode_multi(&multi_log(2)).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        let cut = lines[..lines.len() - 1].join("\n") + "\n";
        assert!(matches!(
            parse_multi(&cut),
            Err(PoseError::Malformed { line: 0, reason }) if reason.contains("missing end footer")
        ));
        let mut extra = text.clone();
        extra.push_str(lines[1]);
        extra.push('\n');
        assert!(matches!(
            parse_multi(&extra),
            Err(PoseError::Malformed { reason, .. }) if reason.contains("extra record")
        ));
    }

    #[test]
    fn a_multi_entity_log_rejects_a_skipped_step_and_a_stalled_clock() {
        let mut log = multi_log(2);
        log.frames[1].step = 3;
        assert!(matches!(
            encode_multi(&log),
            Err(PoseError::OutOfSequence {
                expected: 2,
                found: 3
            })
        ));
        let mut log = multi_log(2);
        log.frames[1].timestamp = log.frames[0].timestamp;
        assert!(matches!(
            encode_multi(&log),
            Err(PoseError::TimeNotIncreasing { step: 2, .. })
        ));
    }

    #[test]
    fn a_multi_entity_log_rejects_nan_and_a_non_json_number() {
        let mut log = multi_log(1);
        log.frames[0].entities[1].root_position[0] = f64::NAN;
        assert!(matches!(
            encode_multi(&log),
            Err(PoseError::NotFinite { step: 1 })
        ));
        let text = encode_multi(&multi_log(1)).unwrap();
        assert!(parse_multi(&text.replace("0.79", "NaN")).is_err());
        assert!(parse_multi(&text.replace("0.79", "+1")).is_err());
    }
}
