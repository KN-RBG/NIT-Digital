// Bei der Fachumstellung nur diese Einstellung ändern.
const SUBJECT = 'NwT';
document.querySelectorAll('[data-subject]').forEach(el => {el.textContent = SUBJECT;});
document.title = SUBJECT + ' – Digitale Werkzeuge und Simulationen | KN-RBG';
