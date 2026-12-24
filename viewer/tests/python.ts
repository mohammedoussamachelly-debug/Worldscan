import { existsSync } from "node:fs";
import { resolve } from "node:path";

/** PYTHON when it is set, else the virtual environment of the repository. */
export function python(): string {
  const local = ["../.venv/Scripts/python.exe", "../.venv/bin/python"].find((p) => existsSync(p));
  return process.env.PYTHON ?? (local ? resolve(local) : "python");
}
