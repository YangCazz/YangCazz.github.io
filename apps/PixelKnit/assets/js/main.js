const toggle = document.querySelector('.nav-toggle');
const menu = document.querySelector('.nav-menu');
function openNav(open) {
    toggle.setAttribute('aria-expanded', String(open));
    menu.classList.toggle('active', open);
}
toggle.onclick = () => openNav(!menu.classList.contains('active'));
document.addEventListener('click', event => {
    if (!toggle.contains(event.target)) openNav(false);
});
document.addEventListener('keydown', event => {
    if (event.key === 'Escape' && menu.classList.contains('active')) {
        openNav(false);
        toggle.focus();
    }
});

export async function init() {
    // Load the versioned entry even on browsers without import map support.
    const {start} = await import('./app.js' + new URL(import.meta.url).search);
    await start();
    if (matchMedia('(prefers-reduced-motion: no-preference) and (min-width: 900px)').matches) {
        import('./effects/ParticleSystem.js')
            .then(({ParticleSystem}) => new ParticleSystem())
            .catch(error => console.warn('背景动效不可用。', error));
    }
}
