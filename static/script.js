function updateFileName() {
  const fileInput = document.getElementById('file');
  const fileStatus = document.getElementById('file-status');

  if (fileInput.files.length > 0) {
    const fileName = fileInput.files[0].name;
    fileStatus.textContent = `📎 File attached: ${fileName}`;
    fileStatus.classList.add('file-attached');
  } else {
    fileStatus.textContent = 'No file selected';
    fileStatus.classList.remove('file-attached');
  }
}

function setOutcomeBadge(outcome) {
  const badge = document.getElementById('outcome-badge');
  const manualOverride = document.getElementById('manual_override');
  if (!badge) {
    return;
  }

  const selectedOutcome = ['r', 'f', 'u'].includes(outcome) ? outcome : 'u';
  badge.setAttribute('data-selected-outcome', selectedOutcome);
  if (manualOverride) {
    manualOverride.value = selectedOutcome;
  }

  badge.classList.remove('r', 'f', 'u');
  badge.classList.add(selectedOutcome);
}

document.addEventListener('DOMContentLoaded', () => {
  const badge = document.getElementById('outcome-badge');
  if (badge) {
    const initialOutcome = badge.getAttribute('data-selected-outcome') || 'u';
    setOutcomeBadge(initialOutcome);
  }

  window.addEventListener('keydown', (event) => {
    const key = event.key.toLowerCase();
    if (key === 'r' || key === 'f' || key === 'u') {
      event.preventDefault();
      setOutcomeBadge(key);
    }
  });
});
