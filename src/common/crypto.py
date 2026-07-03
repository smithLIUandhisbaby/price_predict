from cryptography.fernet import Fernet

DEFAULT_KEY = b'gCA12wW3ZAJ0k5ZoW21marbT2IBVVVJckkJJCFDdTfI='


def self_decode(token, key=DEFAULT_KEY):
    """Decrypt a Fernet-encrypted token (bytes or str) and return the plaintext string."""
    f = Fernet(key)
    if isinstance(token, str):
        token = token.encode('utf-8')
    information = f.decrypt(token)
    return information.decode('utf-8')


def self_encode(plaintext, key=DEFAULT_KEY):
    """Encrypt a plaintext string with Fernet and return the encrypted token as bytes."""
    f = Fernet(key)
    return f.encrypt(plaintext.encode('utf-8'))
