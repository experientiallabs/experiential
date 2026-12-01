//! The waterfall's reading of a dial whose provider refused one optional
//! sampling control before any output (`crate::rejected_controls`).

use super::{AttemptEnd, DeploymentWire};
use crate::errors::Failure;
use crate::rejected_controls::{self, Control};

/// The allow-listed sampling control a dial's pre-output client error refused
/// (`rejected_controls::refused`), with that failure; the dial never opened.
pub(super) fn control_refusal(
    end: &AttemptEnd,
    wire: &DeploymentWire,
) -> Option<(&'static Control, Failure)> {
    match end {
        AttemptEnd::Ladder {
            failure,
            opened: false,
            usage: None,
            ..
        } => rejected_controls::refused(failure, wire).map(|control| (control, failure.clone())),
        _ => None,
    }
}
