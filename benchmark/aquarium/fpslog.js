// Injected into aquarium.html by server.py. Records the time of every frame
// (requestAnimationFrame callbacks run once per presented frame) and sends
// them to the server once a second. Nothing here draws or waits, so it does
// not change what it measures.
(function () {
  let batch = [];
  function frame(t) {
    batch.push(t);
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
