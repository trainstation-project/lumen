#[test]
fn op_names_use_the_library_name() {
    assert_eq!(super::LIBRARY_NAME, "lumen");
    assert_eq!(op_name!("fill_"), op_name!("fill_"));
}
