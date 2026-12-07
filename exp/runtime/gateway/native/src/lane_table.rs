//! A host-pushed table of each lane's public presentation (opt-in).
//!
//! A hosted gateway presents a served rung under a public provider name (a
//! house lane may be masked) and attests its zero-data-retention posture. The
//! host computes those facts from its own rows and pushes them here with
//! [`replace_lane_table`]; the response headers of a served attempt then carry
//! them ([`crate::admission::commit_dependent`]). Until a host pushes a table,
//! nothing changes.
//!
//! The table is swapped whole and atomically. A push that cannot be parsed is
//! refused with a `ValueError` and the previous table stays in force: a bad
//! push never empties the table into "drop every provider header".
//!
//! In `shadow` mode the served attempt keeps its own headers unchanged and
//! adds the table's answer beside them as `x-gateway-provider-native` and
//! `x-gateway-zdr-native`, for the host to compare and strip. In `on` mode the
//! table's answer replaces `x-gateway-provider` (dropped for an unknown rung)
//! and adds `x-gateway-zdr`.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use serde::Deserialize;
use std::collections::HashMap;
use std::sync::{Arc, LazyLock, RwLock};

/// The marker a host-derived bring-your-own-key variant carries after its
/// base row: `mp-<row>-c-<connection>`.
const BYOK_VARIANT_MARKER: &str = "-c-";

pub(crate) const PROVIDER_NATIVE_HEADER: &str = "x-gateway-provider-native";
pub(crate) const ZDR_NATIVE_HEADER: &str = "x-gateway-zdr-native";
pub(crate) const ZDR_HEADER: &str = "x-gateway-zdr";

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Mode {
    Shadow,
    On,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct LaneFacts {
    /// The rung's public provider on host-funded traffic (masked when the host
    /// masks it); None when the host can attest the rung's posture but not
    /// name it (the provider header is then dropped).
    #[serde(default)]
    pub(crate) public: Option<String>,
    /// The provider a customer's own-key variant of this rung presents (never masked).
    #[serde(default)]
    pub(crate) byok_public: Option<String>,
    /// The rung's own zero-data-retention posture; None when the host does
    /// not know it (no ZDR header is then attested, never a guess).
    #[serde(default)]
    pub(crate) zero_data_retention: Option<bool>,
    /// Zero data retention only when dispatched under the provider's ZDR constraint.
    #[serde(default)]
    pub(crate) zero_data_retention_on_request: bool,
}

#[derive(Debug, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct LaneTable {
    pub(crate) mode: Mode,
    pub(crate) lanes: HashMap<String, LaneFacts>,
}

/// What the table says about one served rung.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Presentation {
    /// The public provider, or None when the table does not know the rung
    /// (the header is then dropped, never passed through as a wire dialect).
    pub(crate) provider: Option<String>,
    /// The ZDR attestation, or None when the rung or its posture is unknown.
    pub(crate) zdr: Option<bool>,
}

impl LaneTable {
    /// The presentation of `deployment_id`, dispatched ZDR-constrained or not.
    pub(crate) fn present(&self, deployment_id: &str, zdr_constrained: bool) -> Presentation {
        let (base, variant) = match deployment_id.split_once(BYOK_VARIANT_MARKER) {
            Some((base, _connection)) => (base, true),
            None => (deployment_id, false),
        };
        match self.lanes.get(base) {
            None => Presentation {
                provider: None,
                zdr: None,
            },
            Some(facts) => Presentation {
                provider: if variant {
                    facts.byok_public.clone()
                } else {
                    facts.public.clone()
                },
                zdr: facts.zero_data_retention.map(|native| {
                    native || (facts.zero_data_retention_on_request && zdr_constrained)
                }),
            },
        }
    }
}

/// The served rung's lane headers, in the order they sit beside the canonical model.
///
/// `engine_provider` is the engine's own provider header (its wire dialect),
/// or None when it emits none. With no table pushed it is returned as before;
/// see the module docs for `shadow` and `on`.
pub(crate) fn lane_headers(
    engine_provider: Option<String>,
    deployment_id: &str,
    zdr_constrained: bool,
) -> Vec<(String, String)> {
    let presentation =
        current().map(|table| (table.mode, table.present(deployment_id, zdr_constrained)));
    let provider = match &presentation {
        Some((Mode::On, presented)) => presented.provider.clone(),
        _ => engine_provider,
    };
    let mut lane = Vec::new();
    if let Some(provider) = provider {
        lane.push(("x-gateway-provider".to_string(), provider));
    }
    match presentation {
        Some((Mode::On, presented)) => {
            if let Some(zdr) = presented.zdr {
                lane.push((ZDR_HEADER.to_string(), zdr.to_string()));
            }
        }
        Some((Mode::Shadow, presented)) => {
            // Always present in shadow, so the host can tell "drop" (empty)
            // from "not compared": its own answer is compared with these.
            lane.push((
                PROVIDER_NATIVE_HEADER.to_string(),
                presented.provider.unwrap_or_default(),
            ));
            lane.push((
                ZDR_NATIVE_HEADER.to_string(),
                presented.zdr.map(|zdr| zdr.to_string()).unwrap_or_default(),
            ));
        }
        None => {}
    }
    lane
}

static TABLE: LazyLock<RwLock<Option<Arc<LaneTable>>>> = LazyLock::new(|| RwLock::new(None));

/// The table in force, or None before any push.
#[cfg(not(test))]
pub(crate) fn current() -> Option<Arc<LaneTable>> {
    global()
}

fn global() -> Option<Arc<LaneTable>> {
    TABLE.read().ok().and_then(|table| table.clone())
}

// Tests run in parallel threads and other modules' tests build headers too,
// so under test the table in force is this thread's own.
#[cfg(test)]
thread_local! {
    static TEST_TABLE: std::cell::RefCell<Option<Arc<LaneTable>>> = const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
pub(crate) fn current() -> Option<Arc<LaneTable>> {
    TEST_TABLE.with(|table| table.borrow().clone())
}

#[cfg(test)]
pub(crate) fn set_for_test(json: Option<&str>) {
    let table = json.map(|json| Arc::new(serde_json::from_str::<LaneTable>(json).unwrap()));
    TEST_TABLE.with(|slot| *slot.borrow_mut() = table);
}

/// Parse and swap in a new table; the old one stays on any error.
pub(crate) fn replace(json: &str) -> Result<usize, String> {
    let table: LaneTable =
        serde_json::from_str(json).map_err(|error| format!("invalid lane table: {error}"))?;
    let lanes = table.lanes.len();
    let mut slot = TABLE
        .write()
        .map_err(|_| "lane table lock poisoned".to_string())?;
    *slot = Some(Arc::new(table));
    Ok(lanes)
}

/// Swap in the host's lane presentation table (see the module docs).
///
/// Returns the number of lanes now in force.
///
/// Raises:
///     ValueError: The document is not a valid table; the previous one stays.
#[pyfunction]
pub(crate) fn replace_lane_table(json: &str) -> PyResult<usize> {
    replace(json).map_err(PyValueError::new_err)
}

#[cfg(test)]
#[path = "lane_table_test.rs"]
mod tests;
