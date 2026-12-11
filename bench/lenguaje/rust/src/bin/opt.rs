fn main() {
    let v = if cfg!(feature = "unchecked") { "opt-unchecked" } else { "opt" };
    lenguaje::harness::main_with("rust", v, lenguaje::opt::make);
}
