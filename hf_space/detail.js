const viewer = element.querySelector(".detail-view");
const overviews = [...viewer.querySelectorAll("[data-overview]")];
const images = overviews.map((overview) => overview.querySelector("img"));
const squares = overviews.map((overview) => overview.querySelector(".detail-square"));
const canvases = [...viewer.querySelectorAll("[data-crop]")];
const sizeInput = viewer.querySelector("[data-crop-size]");
const sizeLabel = viewer.querySelector("[data-crop-size-label]");
const clamp = (value, min, max) => Math.min(max, Math.max(value, min));
let centerX = 0;
let centerY = 0;
let cropSize = 0;
let needsReset = true;

function imageBounds(overview) {
  const { clientWidth, clientHeight } = overview;
  const scale = Math.min(clientWidth / images[0].naturalWidth, clientHeight / images[0].naturalHeight);
  return {
    scale,
    left: (clientWidth - images[0].naturalWidth * scale) / 2,
    top: (clientHeight - images[0].naturalHeight * scale) / 2,
  };
}

function refresh() {
  if (!viewer.open || !images.every((image) => image.complete && image.naturalWidth)) return;
  const { naturalWidth: width, naturalHeight: height } = images[0];
  const minSize = Math.min(8, width, height);
  const maxSize = Math.min(width, height);
  if (needsReset) {
    centerX = width / 2;
    centerY = height / 2;
    cropSize = Math.round(canvases[0].clientWidth / 2);
    needsReset = false;
  }
  sizeInput.min = minSize;
  sizeInput.max = maxSize;
  cropSize = clamp(cropSize, minSize, maxSize);
  sizeInput.value = cropSize;
  sizeLabel.textContent = `${cropSize} × ${cropSize} px`;
  const x = clamp(Math.round(centerX - cropSize / 2), 0, width - cropSize);
  const y = clamp(Math.round(centerY - cropSize / 2), 0, height - cropSize);
  centerX = x + cropSize / 2;
  centerY = y + cropSize / 2;

  overviews.forEach((overview, index) => {
    const { scale, left, top } = imageBounds(overview);
    const square = squares[index];
    square.style.display = "block";
    square.style.left = `${left + x * scale}px`;
    square.style.top = `${top + y * scale}px`;
    square.style.width = square.style.height = `${cropSize * scale}px`;

    const canvas = canvases[index];
    const pixels = Math.max(1, Math.round(canvas.clientWidth * window.devicePixelRatio));
    if (canvas.width !== pixels || canvas.height !== pixels) canvas.width = canvas.height = pixels;
    const context = canvas.getContext("2d");
    context.clearRect(0, 0, pixels, pixels);
    context.drawImage(images[index], x, y, cropSize, cropSize, 0, 0, pixels, pixels);
  });
}

function moveToPointer(event, overview) {
  const { left, top, scale } = imageBounds(overview);
  if (!scale || needsReset) return;
  const bounds = overview.getBoundingClientRect();
  centerX = (event.clientX - bounds.left - left) / scale;
  centerY = (event.clientY - bounds.top - top) / scale;
  refresh();
}

overviews.forEach((overview) => {
  overview.addEventListener("pointerdown", (event) => {
    if (!event.isPrimary || event.button !== 0) return;
    overview.setPointerCapture(event.pointerId);
    moveToPointer(event, overview);
  });
  overview.addEventListener("pointermove", (event) => {
    if (overview.hasPointerCapture(event.pointerId)) moveToPointer(event, overview);
  });
  overview.addEventListener("keydown", (event) => {
    const direction = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[event.key];
    if (!direction || needsReset) return;
    event.preventDefault();
    const step = Math.max(1, Math.round(cropSize * (event.shiftKey ? 0.5 : 0.1)));
    centerX += direction[0] * step;
    centerY += direction[1] * step;
    refresh();
  });
});
sizeInput.addEventListener("input", () => {
  cropSize = Number(sizeInput.value);
  refresh();
});
viewer.querySelector("[data-actual-size]").addEventListener("click", () => {
  cropSize = canvases[0].width;
  refresh();
});
viewer.addEventListener("toggle", refresh);
const observer = new ResizeObserver(refresh);
overviews.forEach((overview) => observer.observe(overview));
images.forEach((image) => image.addEventListener("load", refresh));

viewer.setImages = (files) => {
  if (!Array.isArray(files) || files.length !== 2 || files.some((file) => !file?.url)) return;
  needsReset = true;
  images.forEach((image, index) => { image.src = files[index].url; });
  viewer.hidden = false;
  refresh();
};

viewer.showDetails = () => {
  if (viewer.hidden) return;
  viewer.open = true;
  viewer.querySelector("summary").focus({ preventScroll: true });
  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  viewer.scrollIntoView({ block: "start", behavior: reducedMotion ? "auto" : "smooth" });
};
