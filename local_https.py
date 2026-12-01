"""
HTTPS for phones on the local network: this PC's addresses, a certificate phones accept, and the
link as a QR code.

Phones only let a web page use the camera over HTTPS. The certificates here are made like
mkcert's: a small certificate authority for this PC (.certs/ca.pem, made once) signs the server
certificate (.certs/cert.pem, made again when the PC's address changes). The server certificate
meets Apple's rules for TLS certificates (iOS 13+ / macOS 10.15+: "server authentication" extended
key usage, at most 825 days, SHA-256, RSA 2048, names in subjectAltName) - Safari rejects
certificates that break them, even after "visit this website".

Two ways for a phone to accept it:
  * tap through the warning once ("Show Details -> visit this website" in Safari,
    "Advanced -> Proceed" in Chrome), or
  * install the CA once (http://<PC>:<port>/ca, then on iPhone: Settings -> Profile Downloaded ->
    Install, and Settings -> General -> About -> Certificate Trust Settings -> turn it on): no
    warnings after that. Remove the profile when you are done testing.
"""
import datetime
import ipaddress
import os
import socket

HERE = os.path.dirname(os.path.abspath(__file__))
CERT_DIR = os.path.join(HERE, ".certs")
CA_FILE = os.path.join(CERT_DIR, "ca.pem")
CA_KEY = os.path.join(CERT_DIR, "ca-key.pem")
CERT_FILE = os.path.join(CERT_DIR, "cert.pem")
KEY_FILE = os.path.join(CERT_DIR, "key.pem")
CA_NAME = "Ring Try-On local CA (this PC)"


def local_addresses():
    """This PC's IPv4 addresses, the one used for the default route first."""
    found = []
    try:  # the address the PC would use to reach the internet (no packet is sent)
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            found.append(s.getsockname()[0])
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            found.append(info[4][0])
    except OSError:
        pass
    out = []
    for a in found:
        if a not in out and not a.startswith("127.") and not a.startswith("169.254."):
            out.append(a)
    return out


def free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def print_qr(url):
    """The link as a QR code in the terminal (skipped where the terminal can't show it)."""
    try:
        import qrcode
        qr = qrcode.QRCode(border=1)
        qr.add_data(url)
        qr.print_ascii(invert=True)
    except Exception:
        pass


def _now():
    return datetime.datetime.now(datetime.timezone.utc)


def _write_key(key, path):
    from cryptography.hazmat.primitives import serialization
    with open(path, "wb") as f:
        f.write(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.TraditionalOpenSSL,
                                  serialization.NoEncryption()))


def _write_cert(cert, path):
    from cryptography.hazmat.primitives import serialization
    with open(path, "wb") as f:
        f.write(cert.public_bytes(serialization.Encoding.PEM))


def _load(path, loader):
    try:
        with open(path, "rb") as f:
            return loader(f.read())
    except (OSError, ValueError):
        return None


def _ensure_ca():
    """(ca_cert, ca_key): this PC's own certificate authority, made once and kept."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    cert = _load(CA_FILE, x509.load_pem_x509_certificate)
    key = _load(CA_KEY, lambda b: serialization.load_pem_private_key(b, None))
    if cert is not None and key is not None and cert.not_valid_after_utc > _now() + datetime.timedelta(days=30):
        return cert, key
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, CA_NAME),
                      x509.NameAttribute(NameOID.ORGANIZATION_NAME, "Ring Try-On (local testing)")])
    ski = x509.SubjectKeyIdentifier.from_public_key(key.public_key())
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(_now() - datetime.timedelta(days=1))
            .not_valid_after(_now() + datetime.timedelta(days=3650))
            .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
            .add_extension(x509.KeyUsage(digital_signature=True, key_cert_sign=True, crl_sign=True,
                                         content_commitment=False, key_encipherment=False, data_encipherment=False,
                                         key_agreement=False, encipher_only=False, decipher_only=False), critical=True)
            .add_extension(ski, critical=False)
            .sign(key, hashes.SHA256()))
    os.makedirs(CERT_DIR, exist_ok=True)
    _write_key(key, CA_KEY)
    _write_cert(cert, CA_FILE)
    return cert, key


def ensure_certificate(addresses):
    """Server certificate + key for localhost and `addresses`, signed by this PC's CA (made again
    when the addresses change or it gets old). Returns (certfile, keyfile)."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

    ca_cert, ca_key = _ensure_ca()
    wanted = {"127.0.0.1", *addresses}
    cert = _load(CERT_FILE, x509.load_pem_x509_certificate)
    if cert is not None and os.path.exists(KEY_FILE):
        try:
            san = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
            have = {str(ip) for ip in san.get_values_for_type(x509.IPAddress)}
            eku = cert.extensions.get_extension_for_class(x509.ExtendedKeyUsage).value
            if (wanted <= have and ExtendedKeyUsageOID.SERVER_AUTH in eku and cert.issuer == ca_cert.subject
                    and cert.not_valid_after_utc > _now() + datetime.timedelta(days=14)):
                return CERT_FILE, KEY_FILE
        except x509.ExtensionNotFound:   # an older certificate of this app: make a compliant one
            pass
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    host = socket.gethostname()
    alt = [x509.DNSName("localhost")] + [x509.IPAddress(ipaddress.ip_address(a)) for a in sorted(wanted)]
    cert = (x509.CertificateBuilder()
            .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, f"Ring Try-On on {host}"[:64])]))
            .issuer_name(ca_cert.subject).public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(_now() - datetime.timedelta(days=1))
            .not_valid_after(_now() + datetime.timedelta(days=397))       # Apple: at most 825 days
            .add_extension(x509.SubjectAlternativeName(alt), critical=False)
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .add_extension(x509.KeyUsage(digital_signature=True, key_encipherment=True, content_commitment=False,
                                         data_encipherment=False, key_agreement=False, key_cert_sign=False,
                                         crl_sign=False, encipher_only=False, decipher_only=False), critical=True)
            .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
            .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False)
            .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()), critical=False)
            .sign(ca_key, hashes.SHA256()))
    _write_key(key, KEY_FILE)
    _write_cert(cert, CERT_FILE)
    return CERT_FILE, KEY_FILE


def ca_der():
    """This PC's CA certificate as DER bytes (what iOS installs as a profile)."""
    from cryptography.hazmat.primitives import serialization
    cert, _ = _ensure_ca()
    return cert.public_bytes(serialization.Encoding.DER)
