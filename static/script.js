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