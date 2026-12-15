//! Ids written before the Synaptext rename, for files written before the rename.
//!
//! Historical records, locked split manifests (whose sha256 a protocol pins), audit records and a dev fork's git tags
//! carry the ids the toolkit had before it was called Synaptext. They are never rewritten, so a reader maps each older
//! id to the current one through [`IDS`]; every writer writes the current id only. This table, and its Python copy in
//! synaptext/legacy.py, is the only place the older ids appear in code. A test of the development repository, which
//! the public release does not hold, keeps the two copies equal and checks that no other code names an older id.

/// (older id, current id): schema ids, a record field and the git tags of a dev fork.
pub const IDS: &[(&str, &str)] = &[
    ("n2t.split_manifest/1", "synaptext.split_manifest/1"),
    ("n2t.split_manifest/2", "synaptext.split_manifest/2"),
    ("n2t.submission/1", "synaptext.submission/1"),
    ("n2t.prereg/1", "synaptext.prereg/1"),
    ("n2t.dev_resolved/1", "synaptext.dev_resolved/1"),
    ("n2t.dev_spec/1", "synaptext.dev_spec/1"),
    ("n2t.dev_attest/1", "synaptext.dev_attest/1"),
    ("n2t.labels/1", "synaptext.labels/1"),
    ("n2t.label_store/1", "synaptext.label_store/1"),
    ("n2t.dataset/1", "synaptext.dataset/1"),
    ("n2t.e25_rescore/1", "synaptext.e25_rescore/1"),
    ("n2t_version", "synaptext_version"),
    ("n2t/upstream", "synaptext/upstream"),
    ("n2t/pristine", "synaptext/pristine"),
];

/// The current id of `id`: itself, unless it is an older id in [`IDS`].
pub fn current(id: &str) -> &str {
    IDS.iter().find(|(old, _)| *old == id).map_or(id, |(_, new)| new)
}

/// The older id of a current one, if it had one.
pub fn older(id: &str) -> Option<&'static str> {
    IDS.iter().find(|(_, new)| *new == id).map(|(old, _)| *old)
}

/// `doc[key]`, else `doc[<key's older id>]` (a record written before the rename); `Null` when neither is there.
pub fn field<'a>(doc: &'a serde_json::Value, key: &str) -> &'a serde_json::Value {
    match (&doc[key], older(key)) {
        (serde_json::Value::Null, Some(old)) => &doc[old],
        (v, _) => v,
    }
}

/// Parses a TOML document as `T` after renaming its older top-level keys to the current ones.
pub fn from_toml<T: serde::de::DeserializeOwned>(text: &str) -> anyhow::Result<T> {
    let mut table: toml::Table = toml::from_str(text)?;
    for (old, new) in IDS {
        if let Some(v) = table.remove(*old) {
            table.entry(new.to_string()).or_insert(v);
        }
    }
    Ok(toml::Value::Table(table).try_into()?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_older_id_maps_to_the_current_one_and_back() {
        assert_eq!(current("n2t.split_manifest/1"), "synaptext.split_manifest/1");
        assert_eq!(current("synaptext.split_manifest/1"), "synaptext.split_manifest/1");
        assert_eq!(current("other/1"), "other/1");
        assert_eq!(older("synaptext_version"), Some("n2t_version"));
        assert_eq!(older("synaptext.view/1"), None);
        for (old, new) in IDS {
            assert_eq!((current(old), older(new)), (*new, Some(*old)));
            assert_ne!(old, new);
        }
    }

    #[test]
    fn a_field_is_read_under_its_older_name_when_the_current_one_is_missing() {
        let doc = serde_json::json!({"n2t_version": "0.1.0"});
        assert_eq!(field(&doc, "synaptext_version"), "0.1.0");
        let doc = serde_json::json!({"n2t_version": "0.1.0", "synaptext_version": "0.2.0"});
        assert_eq!(field(&doc, "synaptext_version"), "0.2.0");
        assert!(field(&serde_json::json!({}), "synaptext_version").is_null());
    }

    #[test]
    fn toml_keys_are_renamed_before_parsing() {
        #[derive(serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        struct M {
            synaptext_version: String,
        }
        let m: M = from_toml("n2t_version = \"0.1.0\"\n").unwrap();
        assert_eq!(m.synaptext_version, "0.1.0");
        let m: M = from_toml("synaptext_version = \"0.2.0\"\n").unwrap();
        assert_eq!(m.synaptext_version, "0.2.0");
    }
}
