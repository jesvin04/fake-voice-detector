const btn = document.getElementById('uploadBtn')
btn.addEventListener('click', async () => {
const input = document.getElementById('audioFile')
if (!input.files.length) return alert('Choose an audio file')
const fd = new FormData()
fd.append('audio', input.files[0])


document.getElementById('status').innerText = 'Predicting...'
const res = await fetch('/predict', { method: 'POST', body: fd })
const data = await res.json()
if (res.ok) {
document.getElementById('status').innerText = `${data.prediction} (confidence: ${(data.confidence*100).toFixed(2)}%)`
} else {
document.getElementById('status').innerText = 'Error: ' + (data.error || 'unknown')
}
})