const gallery = document.querySelector('.home-gallery');
const slides = [...gallery.querySelectorAll('.gallery-slide')];
const controls = gallery.querySelector('.gallery-controls');
const counter = gallery.querySelector('.gallery-counter');
let index = 0;

function advance(step) {
  const keepFocus = slides[index].matches(':focus');
  slides[index].hidden = true;
  index = (index + step + slides.length) % slides.length;
  slides[index].hidden = false;
  counter.textContent = (index + 1) + ' / ' + slides.length;
  if (keepFocus) slides[index].focus({ preventScroll: true });
}

controls.querySelectorAll('[data-step]').forEach(button => {
  button.addEventListener('click', () => advance(Number(button.dataset.step)));
});
gallery.addEventListener('keydown', event => {
  if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
  if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') {
    event.preventDefault();
    advance(event.key === 'ArrowRight' ? 1 : -1);
  }
});

// Only a deliberate horizontal swipe changes projects. Leave page scroll and zoom to the browser.
const track = gallery.querySelector('.gallery-slides');
let start = null;
track.addEventListener('touchstart', event => {
  start = event.touches.length === 1 ? event.touches[0] : null;
}, { passive: true });
track.addEventListener('touchcancel', () => { start = null; });
track.addEventListener('touchend', event => {
  if (!start) return;
  const { clientX, clientY } = event.changedTouches[0];
  const dx = clientX - start.clientX;
  const dy = clientY - start.clientY;
  start = null;
  if (Math.abs(dx) > 40 && Math.abs(dx) > Math.abs(dy)) {
    if (event.cancelable) event.preventDefault();
    advance(dx < 0 ? 1 : -1);
  }
});
controls.hidden = slides.length < 2;
