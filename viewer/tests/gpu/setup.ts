import { execFileSync } from "node:child_process";
import { python } from "../python";

export default function setup(): void {
  execFileSync(python(), ["tests/gpu/make_fixture.py", "tests/gpu/fixture"], { stdio: "inherit" });
}
