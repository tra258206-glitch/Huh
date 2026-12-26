// mic.js: hands the raw microphone signal to the page, untouched. Runs in the audio thread.
registerProcessor('tap', class extends AudioWorkletProcessor {
  process([input]) { if (input[0]) this.port.postMessage(input[0].slice()); return true }
})
