use super::*;

const TABLE_JSON: &str = r#"{
  "mode": "on",
  "lanes": {
    "mp-house": {"public": "experiential_cloud", "byok_public": "openrouter",
                 "zero_data_retention": false, "zero_data_retention_on_request": true},
    "mp-zdr": {"public": "anthropic", "byok_public": "anthropic", "zero_data_retention": true},
    "mp-unknown-posture": {"public": "openai", "byok_public": "openai"},
    "mp-posture-only": {"zero_data_retention": true}
  }
}"#;

fn table() -> LaneTable {
    serde_json::from_str(TABLE_JSON).unwrap()
}

#[test]
fn a_masked_house_rung_presents_its_public_name() {
    let presented = table().present("mp-house", false);
    assert_eq!(presented.provider.as_deref(), Some("experiential_cloud"));
    assert_eq!(presented.zdr, Some(false));
}

#[test]
fn an_own_key_variant_presents_the_unmasked_provider() {
    let presented = table().present("mp-house-c-0b6f", false);
    assert_eq!(presented.provider.as_deref(), Some("openrouter"));
}

#[test]
fn an_on_request_rung_is_zdr_only_when_dispatched_constrained() {
    assert_eq!(table().present("mp-house", true).zdr, Some(true));
    assert_eq!(table().present("mp-house", false).zdr, Some(false));
    assert_eq!(table().present("mp-zdr", false).zdr, Some(true));
}

#[test]
fn a_rung_whose_posture_is_unknown_attests_nothing() {
    let presented = table().present("mp-unknown-posture", true);
    assert_eq!(presented.provider.as_deref(), Some("openai"));
    assert_eq!(presented.zdr, None);
}

#[test]
fn a_rung_known_only_by_its_posture_attests_zdr_without_a_name() {
    let presented = table().present("mp-posture-only", false);
    assert_eq!(presented.provider, None);
    assert_eq!(presented.zdr, Some(true));
}

#[test]
fn an_unknown_rung_presents_nothing() {
    let presented = table().present("mp-new", true);
    assert_eq!(
        presented,
        Presentation {
            provider: None,
            zdr: None
        }
    );
}

#[test]
fn a_bad_push_keeps_the_table_in_force() {
    // The only test that touches the process-wide table.
    assert_eq!(replace(TABLE_JSON).unwrap(), 4);
    for bad in [
        "not json",
        r#"{"mode": "on"}"#,
        r#"{"mode": "sometimes", "lanes": {}}"#,
        r#"{"mode": "on", "lanes": {"mp-x": {"public": 7}}}"#,
        r#"{"mode": "on", "lanes": {}, "extra": 1}"#,
    ] {
        assert!(replace(bad).is_err(), "{bad} must be refused");
        let kept = global().expect("the previous table stays");
        assert_eq!(kept.lanes.len(), 4);
        assert_eq!(kept.mode, Mode::On);
    }
}

fn names_and_values(headers: &[(String, String)]) -> Vec<(&str, &str)> {
    headers
        .iter()
        .map(|(name, value)| (name.as_str(), value.as_str()))
        .collect()
}

#[test]
fn lane_headers_without_a_table_are_the_engines_own() {
    set_for_test(None);
    let headers = lane_headers(Some("openrouter".to_string()), "mp-house", false);
    assert_eq!(
        names_and_values(&headers),
        [("x-gateway-provider", "openrouter")]
    );
    assert!(lane_headers(None, "mp-house", false).is_empty());
}

#[test]
fn lane_headers_in_shadow_add_the_tables_answer_beside_the_engines() {
    set_for_test(Some(&TABLE_JSON.replace("\"on\"", "\"shadow\"")));
    let headers = lane_headers(Some("openrouter".to_string()), "mp-house", false);
    set_for_test(None);
    assert_eq!(
        names_and_values(&headers),
        [
            ("x-gateway-provider", "openrouter"),
            ("x-gateway-provider-native", "experiential_cloud"),
            ("x-gateway-zdr-native", "false"),
        ]
    );
}

#[test]
fn lane_headers_on_present_the_public_name_then_the_attestation() {
    set_for_test(Some(TABLE_JSON));
    let known = lane_headers(Some("openrouter".to_string()), "mp-house", false);
    let unknown = lane_headers(Some("openrouter".to_string()), "mp-new", false);
    set_for_test(None);
    assert_eq!(
        names_and_values(&known),
        [
            ("x-gateway-provider", "experiential_cloud"),
            ("x-gateway-zdr", "false")
        ]
    );
    assert!(
        unknown.is_empty(),
        "an unknown rung drops the dialect, never passes it"
    );
}
