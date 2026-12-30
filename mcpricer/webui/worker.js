// The pricing thread of the live demo: the C++ core compiled to WebAssembly (tools/build_web.py), driven batch by
// batch so that the page can show progress. The page cancels a run by terminating this worker.
import createEngine from "./engine/engine.js";

const engine = createEngine();

onmessage = async ({ data: { ticket, paths } }) => {
  let core;
  try {
    core = await engine;
  } catch (error) {
    postMessage({ type: "broken", message: String(error) });
    return;
  }
  try {
    const problem = core.ccall("web_start", "string", ["string"], [ticket]);
    if (problem) {
      postMessage({ type: "refused", message: problem });
      return;
    }
    const result = () => {
      const seconds = (performance.now() - started) / 1000;
      const price = JSON.parse(core.ccall("web_result", "string", [], []));
      return price && { ...price, seconds };
    };
    const started = performance.now();
    let shown = started;
    for (let share = 0; share < 1; ) {
      share = core.ccall("web_advance", "number", [], []);
      if (share < 1 && performance.now() - shown > 100) {
        shown = performance.now();
        postMessage({ type: "progress", share, price: result() });
      }
    }
    const price = result();
    if (price.grid) price.grid.seconds = price.seconds;
    const sample = paths ? JSON.parse(core.ccall("web_paths", "string", ["string", "number"], [ticket, paths])) : null;
    postMessage({ type: "done", price, paths: sample });
  } catch (error) {
    // A trap leaves the engine in an unknown state: the page throws this worker away.
    postMessage({ type: "broken", message: String(error) });
  }
};
