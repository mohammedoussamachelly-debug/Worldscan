import { execFileSync } from "node:child_process";
import { existsSync } from "node:fs";
import { resolve } from "node:path";

/** Uses PYTHON when it is set, else the virtual environment of the repository. */
export default function setup(): void {
  const local = ["../.venv/Scripts/python.exe", "../.venv/bin/python"].find((p) => existsSync(p));
  const python = process.env.PYTHON ?? (local ? resolve(local) : "python");
  execFileSync(python, ["tests/gpu/make_fixture.py", "tests/gpu/fixture"], { stdio: "inherit" });
}
