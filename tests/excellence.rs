//! `EXCELLENCE_OF_EXECUTION.jsl`, every dialect extension abused at once, does what it claims.

use std::cell::RefCell;
use std::rc::Rc;

use l3i::Runtime;

fn run(runtime: &Runtime, print: &str) {
    let lines = Rc::new(RefCell::new(Vec::new()));
    let printed = lines.clone();
    let print = runtime.bind_function(print, move |line: String| printed.borrow_mut().push(line)).unwrap();
    runtime.set_global("print", &print).unwrap();
    runtime.exec(include_str!("../EXCELLENCE_OF_EXECUTION.jsl")).unwrap();
    // The count, so that a claim nobody reaches is a failure too.
    assert_eq!(lines.borrow().last().map(String::as_str), Some("THE EXCELLENCE OF EXECUTION: 46 claims, all true"));
}

#[test]
fn every_claim_holds() {
    run(&Runtime::new().unwrap(), "dreamweave.print");
}

#[cfg(feature = "data")]
#[test]
fn every_claim_holds_on_the_data_plane() {
    let plan = l3i::extension::RuntimePlan::builder().extension(l3i::data::DataExtension).finalize().unwrap();
    run(&Runtime::from_plan(&plan).unwrap(), "dream.print");
}
