// Bei der Fachumstellung nur diese Einstellung ändern.
const SUBJECT = 'NwT';
document.querySelectorAll('[data-subject]').forEach(el => {el.textContent = SUBJECT;});
document.title = SUBJECT + ' – Digitale Werkzeuge und Simulationen | KN-RBG';

const qrDialog=document.getElementById('qr-dialog');
document.getElementById('qr-open')?.addEventListener('click',()=>qrDialog.showModal());
document.getElementById('qr-close')?.addEventListener('click',()=>qrDialog.close());
qrDialog?.addEventListener('click',e=>{if(e.target===qrDialog)qrDialog.close()});
