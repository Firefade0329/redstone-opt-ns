mod blocks;
mod judge;
mod layout;
mod netlist;
mod search;
mod sim;
mod world;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(|s| s.as_str()) {
        Some("search") if args.len() == 3 => search::run_file(&args[2]),
        Some("netlist") if args.len() == 3 => netlist::run_file(&args[2]),
        Some("layout") if args.len() == 3 => layout::run_file(&args[2]),
        Some("score") if args.len() == 3 => search::score_file(&args[2]),
        Some("trace") if args.len() == 3 => search::trace_file(&args[2]),
        _ => {
            eprintln!("usage: redstone_search search JOB.json   (one JSON result per line on stdout)");
            eprintln!("       redstone_search netlist JOB.json  (abstract netlists, no geometry)");
            eprintln!("       redstone_search layout JOB.json   (blocks realising given netlists)");
            eprintln!("       redstone_search trace  JOB.json   (levels per gt, used by the parity test)");
            std::process::exit(2);
        }
    }
}
