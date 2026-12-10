// Like benchmark/aquarium/fpslog.js, but each frame time is sent as wall-clock
// epoch milliseconds (performance.timeOrigin + rAF timestamp), so it can be
// lined up with the scheduler trace (procwatch records CLOCK_MONOTONIC and
// the realtime/monotonic offset in meta.txt).
(function () {
  let batch = [];
  const origin = performance.timeOrigin;
  function frame(t) {
    batch.push(origin + t);
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
  setInterval(function () {
    if (!batch.length) return;
    const body = JSON.stringify(batch);
    batch = [];
    fetch("/__frames", { method: "POST", body: body, keepalive: true });
  }, 1000);
})();
