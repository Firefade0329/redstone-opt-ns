mod blocks;
mod job;
mod judge;
mod layout;
mod netlist;
mod sim;
mod world;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(|s| s.as_str()) {
        Some("netlist") if args.len() == 3 => netlist::run_file(&args[2]),
        Some("layout") if args.len() == 3 => layout::run_file(&args[2]),
        _ => {
            eprintln!("usage: redstone_search netlist JOB.json  (abstract netlists, no geometry)");
            eprintln!("       redstone_search layout JOB.json   (blocks realising given netlists)");
            eprintln!("Results go to stdout, one JSON object per line.");
            std::process::exit(2);
        }
    }
}
