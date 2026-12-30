// Runs tickets through the WebAssembly engine: reads a JSON list of ticket texts, writes the list of answers.
import { readFileSync } from "node:fs";
import createEngine from "../mcpricer/webui/engine/engine.js";

const core = await createEngine();
const answers = JSON.parse(readFileSync(0, "utf8")).map(({ ticket, paths }) => {
  const problem = core.ccall("web_start", "string", ["string"], [ticket]);
  if (problem) return { problem };
  while (core.ccall("web_advance", "number", [], []) < 1);
  const price = JSON.parse(core.ccall("web_result", "string", [], []));
  return { price, paths: JSON.parse(core.ccall("web_paths", "string", ["string", "number"], [ticket, paths])) };
});
process.stdout.write(JSON.stringify(answers));
