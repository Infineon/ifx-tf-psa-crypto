#!/usr/bin/env python3
"""Generate the tests of the Infineon wolfCrypt driver (ML-DSA, ML-KEM).

Writes tests/suites/test_suite_psa_crypto_ifx_wolfcrypto.data. The reference
values come from dilithium-py (FIPS 204) and kyber-py (FIPS 203). The
parameter checks of the suite are generated here as well, because the
embedded test harness builds a suite from exactly one .data file.

The generated file is committed. To regenerate it:

    pip install dilithium-py==1.4.0 kyber-py==1.2.0 pycryptodome
    scripts/maintainer/generate_ifx_wolfcrypto_tests.py

With --check, the ML-DSA-87 vectors are also compared with the upstream
vectors in tests/suites/test_suite_dispatch_transparent.dilithium_py.data.

Cases with short data lines come first: the test runner keeps its largest
line buffer for the rest of the run, which matters for ML-DSA-87 on devices
with a small heap.
"""

# The FIPS 203/204 *_internal functions give reproducible reference values.
# pylint: disable=protected-access

import argparse
import hashlib
import os
import re
import sys
from importlib import metadata
from typing import Iterator, List

import maintainer_scripts_path # pylint: disable=unused-import
from mbedtls_framework import build_tree, test_case

from dilithium_py.ml_dsa import ML_DSA_44, ML_DSA_65, ML_DSA_87 #type: ignore
from kyber_py.ml_kem import ML_KEM_1024 #type: ignore

REQUIRED_PACKAGES = {'dilithium-py': '1.4.0', 'kyber-py': '1.2.0'}

SUITE = 'test_suite_psa_crypto_ifx_wolfcrypto'
UPSTREAM_MLDSA_DATA = 'tests/suites/test_suite_dispatch_transparent.dilithium_py.data'

MLDSA = {44: ML_DSA_44, 65: ML_DSA_65, 87: ML_DSA_87}
MLKEM = {1024: ML_KEM_1024}

# The ML-DSA seeds of the upstream generator, so that the ML-DSA-87 vectors
# can be compared with the upstream ones.
MLDSA_SEEDS = [b'There was once upon a time a ...', bytes(32)]
MLKEM_SEEDS = [bytes(range(64)), b'There was once upon a time a ...' * 2]
MLKEM_MESSAGES = [b'\x5a' * 32, bytes(32)]

MESSAGE = b'This is a test'
LONG_MESSAGE = b'ACBDEFGHIJ' * 100
CONTEXT_1 = b'\x01'
CONTEXT_255 = bytes(range(255))
MLKEM_Q = 3329

PAIR = {'ML-DSA': 'PSA_KEY_TYPE_ML_DSA_KEY_PAIR',
        'ML-KEM': 'PSA_KEY_TYPE_ML_KEM_KEY_PAIR'}
PUBLIC = {'ML-DSA': 'PSA_KEY_TYPE_ML_DSA_PUBLIC_KEY',
          'ML-KEM': 'PSA_KEY_TYPE_ML_KEM_PUBLIC_KEY'}


def mldsa_dependency(level: int) -> str:
    return f'IFX_WOLFCRYPTO_MLDSA_{level}_ENABLED'


def mlkem_dependency(_bits: int) -> str:
    return 'IFX_WOLFCRYPTO_MLKEM_1024_ENABLED'


def hex_arg(data: bytes) -> str:
    return test_case.hex_string(data)


def describe_bytes(data: bytes, name: str) -> str:
    if not data:
        return f'empty {name}'
    return f'{len(data)}-byte {name}'


def mlkem_with_coefficient(public: bytes, index: int, value: int) -> bytes:
    """Set one 12-bit coefficient of the encoded vector t of a public key."""
    data = bytearray(public)
    offset = 3 * (index // 2)
    if index % 2 == 0:
        data[offset] = value & 0xff
        data[offset + 1] = (data[offset + 1] & 0xf0) | (value >> 8)
    else:
        data[offset + 1] = (data[offset + 1] & 0x0f) | ((value & 0x0f) << 4)
        data[offset + 2] = value >> 4
    return bytes(data)


def mlkem_public_key_is_valid(bits: int, public: bytes) -> bool:
    """The FIPS 203 encapsulation key check, which kyber-py performs."""
    try:
        MLKEM[bits]._encaps_internal(public, bytes(32))
    except ValueError:
        return False
    return True


class MLDSAKey:
    """An ML-DSA key pair derived from a 32-byte seed."""
    #pylint: disable=too-few-public-methods

    def __init__(self, level: int, seed: bytes, number: int) -> None:
        self.level = level
        self.seed = seed
        self.name = f'key#{number}'
        self.public, self.secret = MLDSA[level]._keygen_internal(seed)

    def sign(self, message: bytes, context: bytes, deterministic: bool) -> bytes:
        """FIPS 204 ML-DSA.Sign; hedged signatures use a fixed DRBG seed."""
        scheme = MLDSA[self.level]
        scheme.set_drbg_seed(bytes(48))
        signature = scheme.sign(self.secret, message, ctx=context,
                                deterministic=deterministic)
        assert scheme.verify(self.public, message, signature, ctx=context)
        return signature


class MLKEMKey:
    """An ML-KEM key pair derived from a 64-byte seed (d || z)."""
    #pylint: disable=too-few-public-methods

    def __init__(self, bits: int, seed: bytes, number: int) -> None:
        self.bits = bits
        self.seed = seed
        self.name = f'key#{number}'
        self.public, self.secret = MLKEM[bits].key_derive(seed)
        assert (self.public, self.secret) == \
            MLKEM[bits]._keygen_internal(seed[:32], seed[32:])


MLDSA_KEYS = {level: [MLDSAKey(level, seed, number)
                      for number, seed in enumerate(MLDSA_SEEDS, 1)]
              for level in MLDSA}
MLKEM_KEYS = {bits: [MLKEMKey(bits, seed, number)
                     for number, seed in enumerate(MLKEM_SEEDS, 1)]
              for bits in MLKEM}


def new_case(description: str, function: str, arguments: List[str],
             dependencies: List[str]) -> test_case.TestCase:
    tc = test_case.TestCase()
    tc.set_description(description)
    tc.set_function(function)
    tc.set_arguments(arguments)
    tc.set_dependencies(dependencies)
    return tc


def gen_output_sizes() -> Iterator[test_case.TestCase]:
    for level in MLDSA:
        yield new_case(f'ML-DSA-{level} output sizes within the maximum sizes',
                       'pqc_output_sizes', [PAIR['ML-DSA'], str(level)],
                       [mldsa_dependency(level)])
    for bits in MLKEM:
        yield new_case(f'ML-KEM-{bits} output sizes within the maximum sizes',
                       'pqc_output_sizes', [PAIR['ML-KEM'], str(bits)],
                       [mlkem_dependency(bits)])


def gen_sign_deterministic(level: int) -> Iterator[test_case.TestCase]:
    """Deterministic signatures, compared through their SHA-256 digest."""
    key1, key2 = MLDSA_KEYS[level]
    variants = [
        (False, key1, MESSAGE, b''),
        (False, key2, MESSAGE, b''),
        (False, key1, b'', b''),
        (False, key1, LONG_MESSAGE, b''),
        (True, key1, MESSAGE, b''),
        (True, key1, MESSAGE, CONTEXT_1),
        (True, key1, MESSAGE, CONTEXT_255),
        (True, key2, b'', CONTEXT_1),
    ]
    for with_context, key, message, context in variants:
        signature = key.sign(message, context, deterministic=True)
        api = 'sign_message_with_context' if with_context else 'sign_message'
        description = (f'ML-DSA-{level} deterministic {api} {key.name}, '
                       f'{describe_bytes(message, "message")}')
        if with_context:
            description += ', ' + describe_bytes(context, 'context')
        yield new_case(description, 'mldsa_sign_deterministic',
                       [str(level), str(int(with_context)), hex_arg(key.seed),
                        hex_arg(message), hex_arg(context),
                        hex_arg(hashlib.sha256(signature).digest())],
                       [mldsa_dependency(level)])


def gen_mldsa_checks(level: int) -> Iterator[test_case.TestCase]:
    """Round trips and parameter checks that need no reference output."""
    seed = MLDSA_KEYS[level][0].seed
    dependencies = [mldsa_dependency(level)]
    yield new_case(f'ML-DSA-{level} generate, sign and verify, 1-byte context',
                   'mldsa_sign_verify_round_trip',
                   [str(level), hex_arg(MESSAGE), hex_arg(CONTEXT_1)],
                   dependencies)
    yield new_case(f'ML-DSA-{level} generate, sign and verify, empty message',
                   'mldsa_sign_verify_round_trip',
                   [str(level), hex_arg(b''), hex_arg(b'')], dependencies)
    yield new_case(f'ML-DSA-{level} context of 255 and 256 bytes',
                   'mldsa_context_too_long', [str(level), hex_arg(seed)],
                   dependencies)
    yield new_case(f'ML-DSA-{level} signature buffer too small',
                   'mldsa_sign_buffer_too_small', [str(level), hex_arg(seed)],
                   dependencies)
    yield new_case(f'ML-DSA-{level} key pair export',
                   'pqc_export_key', [PAIR['ML-DSA'], str(level), hex_arg(seed)],
                   dependencies)
    yield new_case(f'ML-DSA-{level} maximum-size output buffers',
                   'pqc_max_size_buffers',
                   [PAIR['ML-DSA'], str(level), hex_arg(seed)], dependencies)


def gen_mldsa_common() -> Iterator[test_case.TestCase]:
    """Parameter checks that do not depend on the parameter set."""
    seed = MLDSA_KEYS[44][0].seed
    dependencies = [mldsa_dependency(44)]
    yield new_case('ML-DSA-44 usage flags and key type',
                   'mldsa_usage_checks', ['44', hex_arg(seed)], dependencies)
    for alg, name in [('PSA_ALG_HASH_ML_DSA(PSA_ALG_SHA_256)', 'HashML-DSA'),
                      ('PSA_ALG_DETERMINISTIC_HASH_ML_DSA(PSA_ALG_SHA_512)',
                       'deterministic HashML-DSA')]:
        yield new_case(f'ML-DSA-44 {name} is rejected',
                       'mldsa_algorithm_rejected', ['44', hex_arg(seed), alg],
                       dependencies)
    rejected = [
        ('seed of 31 bytes', '44', seed[:31],
         'PSA_ERROR_INVALID_ARGUMENT', 'PSA_ERROR_INVALID_ARGUMENT'),
        ('seed of 33 bytes', '44', seed + b'\x00',
         'PSA_ERROR_INVALID_ARGUMENT', 'PSA_ERROR_INVALID_ARGUMENT'),
        ('seed without key size', '0', seed,
         'PSA_ERROR_NOT_SUPPORTED', 'PSA_ERROR_INVALID_ARGUMENT'),
        ('seed with key size 128', '128', seed,
         'PSA_ERROR_NOT_SUPPORTED', 'PSA_ERROR_INVALID_ARGUMENT'),
    ]
    for name, bits, data, status, alternative in rejected:
        yield new_case(f'ML-DSA key pair import rejected: {name}',
                       'import_key_rejected',
                       [PAIR['ML-DSA'], bits, hex_arg(data), status, alternative],
                       dependencies)
    for bits, status, alternative in [('128', 'PSA_ERROR_NOT_SUPPORTED',
                                       'PSA_ERROR_INVALID_ARGUMENT'),
                                      ('0', 'PSA_ERROR_INVALID_ARGUMENT',
                                       'PSA_ERROR_NOT_SUPPORTED')]:
        yield new_case(f'ML-DSA key generation rejected: key size {bits}',
                       'generate_key_rejected',
                       [PAIR['ML-DSA'], bits, status, alternative], dependencies)


def gen_mlkem_checks(bits: int) -> Iterator[test_case.TestCase]:
    """ML-KEM round trips and parameter checks."""
    seed = MLKEM_KEYS[bits][0].seed
    dependencies = [mlkem_dependency(bits)]
    ciphertext_size = len(MLKEM[bits]._encaps_internal(
        MLKEM_KEYS[bits][0].public, bytes(32))[1])
    yield new_case(f'ML-KEM-{bits} key pair export',
                   'pqc_export_key', [PAIR['ML-KEM'], str(bits), hex_arg(seed)],
                   dependencies)
    yield new_case(f'ML-KEM-{bits} maximum-size output buffers',
                   'pqc_max_size_buffers',
                   [PAIR['ML-KEM'], str(bits), hex_arg(seed)], dependencies)
    yield new_case(f'ML-KEM-{bits} generate, encapsulate and decapsulate',
                   'mlkem_round_trip', [str(bits), hex_arg(b''), '0'],
                   dependencies)
    yield new_case(f'ML-KEM-{bits} encapsulate with the key pair',
                   'mlkem_round_trip', [str(bits), hex_arg(seed), '0'],
                   dependencies)
    yield new_case(f'ML-KEM-{bits} encapsulate with the public key',
                   'mlkem_round_trip', [str(bits), hex_arg(seed), '1'],
                   dependencies)
    yield new_case(f'ML-KEM-{bits} buffer size, algorithm and usage checks',
                   'mlkem_parameter_checks', [str(bits), hex_arg(seed)],
                   dependencies)
    for length, name in [(0, 'empty ciphertext'),
                         (ciphertext_size - 1, 'ciphertext one byte short'),
                         (ciphertext_size + 1, 'ciphertext one byte long')]:
        yield new_case(f'ML-KEM-{bits} decapsulate rejected: {name}',
                       'mlkem_decapsulate_ciphertext_length',
                       [str(bits), hex_arg(seed), str(length),
                        'PSA_ERROR_INVALID_ARGUMENT'], dependencies)
    rejected = [
        ('seed of 63 bytes', str(bits), seed[:63],
         'PSA_ERROR_INVALID_ARGUMENT', 'PSA_ERROR_INVALID_ARGUMENT'),
        ('seed with key size 1023', '1023', seed,
         'PSA_ERROR_NOT_SUPPORTED', 'PSA_ERROR_INVALID_ARGUMENT'),
        # The wolfCrypt ports build ML-KEM-1024 only.
        ('ML-KEM-768 seed', '768', seed,
         'PSA_ERROR_NOT_SUPPORTED', 'PSA_ERROR_NOT_SUPPORTED'),
    ]
    for name, key_bits, data, status, alternative in rejected:
        yield new_case(f'ML-KEM key pair import rejected: {name}',
                       'import_key_rejected',
                       [PAIR['ML-KEM'], key_bits, hex_arg(data), status,
                        alternative], dependencies)
    yield new_case('ML-KEM key generation rejected: ML-KEM-768',
                   'generate_key_rejected',
                   [PAIR['ML-KEM'], '768', 'PSA_ERROR_NOT_SUPPORTED',
                    'PSA_ERROR_NOT_SUPPORTED'], dependencies)


def gen_coexistence() -> Iterator[test_case.TestCase]:
    """An ML-DSA signature inside an open MXCrypto hash operation."""
    first = b'abc' * 21
    second = b'xyz' * 33
    yield new_case('ML-DSA-44 signature inside a multipart SHA-256 operation',
                   'mldsa_with_interleaved_hash',
                   ['44', hex_arg(MLDSA_KEYS[44][0].seed), hex_arg(first),
                    hex_arg(second), hex_arg(hashlib.sha256(first + second).digest())],
                   [mldsa_dependency(44), 'IFX_PSA_MXCRYPTO_PRESENT'])


def gen_public_keys() -> Iterator[test_case.TestCase]:
    """Public keys derived from seeds (compared through their SHA-256 digest),
    public key export and import checks."""
    for level, keys in MLDSA_KEYS.items():
        for key in keys:
            yield new_case(f'ML-DSA-{level} export public key from seed {key.name}',
                           'pqc_export_public_from_seed',
                           [PAIR['ML-DSA'], str(level), hex_arg(key.seed),
                            hex_arg(hashlib.sha256(key.public).digest())],
                           [mldsa_dependency(level)])
    for bits, keys in MLKEM_KEYS.items():
        for key in keys:
            yield new_case(f'ML-KEM-{bits} export public key from seed {key.name}',
                           'pqc_export_public_from_seed',
                           [PAIR['ML-KEM'], str(bits), hex_arg(key.seed),
                            hex_arg(hashlib.sha256(key.public).digest())],
                           [mlkem_dependency(bits)])
    for level, keys in MLDSA_KEYS.items():
        yield new_case(f'ML-DSA-{level} public key export',
                       'pqc_export_key',
                       [PUBLIC['ML-DSA'], str(level), hex_arg(keys[0].public)],
                       [mldsa_dependency(level)])
    for bits, keys in MLKEM_KEYS.items():
        yield new_case(f'ML-KEM-{bits} public key export',
                       'pqc_export_key',
                       [PUBLIC['ML-KEM'], str(bits), hex_arg(keys[0].public)],
                       [mlkem_dependency(bits)])
    public = MLDSA_KEYS[44][0].public
    rejected = [
        ('one byte short', '0', public[:-1]),
        ('one byte long', '0', public + b'\x00'),
        ('size does not match the key size', '65', public),
    ]
    for name, bits, data in rejected:
        yield new_case(f'ML-DSA public key import rejected: {name}',
                       'import_key_rejected',
                       [PUBLIC['ML-DSA'], bits, hex_arg(data),
                        'PSA_ERROR_INVALID_ARGUMENT',
                        'PSA_ERROR_INVALID_ARGUMENT'],
                       [mldsa_dependency(44)])
    for bits, keys in MLKEM_KEYS.items():
        yield new_case(f'ML-KEM-{bits} public key import rejected: one byte short',
                       'import_key_rejected',
                       [PUBLIC['ML-KEM'], '0', hex_arg(keys[0].public[:-1]),
                        'PSA_ERROR_INVALID_ARGUMENT',
                        'PSA_ERROR_INVALID_ARGUMENT'],
                       [mlkem_dependency(bits)])
    for bits, keys in MLKEM_KEYS.items():
        public = keys[0].public
        last = (len(public) - 32) * 2 // 3 - 1
        variants = [
            ('import rejected: first coefficient 3329', 0, MLKEM_Q,
             'PSA_ERROR_INVALID_ARGUMENT'),
            ('import rejected: last coefficient 4095', last, 4095,
             'PSA_ERROR_INVALID_ARGUMENT'),
            ('with second coefficient 3328 accepted', 1, MLKEM_Q - 1,
             'PSA_SUCCESS'),
        ]
        for name, index, value, status in variants:
            data = mlkem_with_coefficient(public, index, value)
            assert data != public
            assert mlkem_public_key_is_valid(bits, data) == (status == 'PSA_SUCCESS')
            yield new_case(f'ML-KEM-{bits} public key {name}',
                           'mlkem_public_key_coefficient',
                           [str(bits), hex_arg(data), status],
                           [mlkem_dependency(bits)])


def gen_mlkem_decapsulate() -> Iterator[test_case.TestCase]:
    """Decapsulation vectors, including implicit rejection."""
    for bits, keys in MLKEM_KEYS.items():
        scheme = MLKEM[bits]
        for key, message in zip(keys, MLKEM_MESSAGES):
            shared_secret, ciphertext = scheme._encaps_internal(key.public, message)
            assert scheme.decaps(key.secret, ciphertext) == shared_secret
            yield new_case(f'ML-KEM-{bits} decapsulate {key.name}',
                           'mlkem_decapsulate',
                           [str(bits), hex_arg(key.seed), hex_arg(ciphertext),
                            hex_arg(shared_secret)],
                           [mlkem_dependency(bits)])
            modified = ciphertext[:-1] + bytes([ciphertext[-1] ^ 0x01])
            rejection = scheme.decaps(key.secret, modified)
            assert rejection != shared_secret
            yield new_case(f'ML-KEM-{bits} decapsulate {key.name}, '
                           'modified ciphertext (implicit rejection)',
                           'mlkem_decapsulate',
                           [str(bits), hex_arg(key.seed), hex_arg(modified),
                            hex_arg(rejection)],
                           [mlkem_dependency(bits)])


def gen_verify(level: int) -> Iterator[test_case.TestCase]:
    """Verification of deterministic and hedged reference signatures."""
    key1, key2 = MLDSA_KEYS[level]
    variants = [
        (False, key1, MESSAGE, b'', True),
        (False, key1, MESSAGE, b'', False),
        (True, key1, MESSAGE, b'', True),
        (True, key1, MESSAGE, b'', False),
        (True, key1, MESSAGE, CONTEXT_1, True),
        (True, key2, b'', CONTEXT_255, False),
    ]
    for with_context, key, message, context, deterministic in variants:
        signature = key.sign(message, context, deterministic)
        alg = 'PSA_ALG_DETERMINISTIC_ML_DSA' if deterministic else 'PSA_ALG_ML_DSA'
        kind = 'deterministic' if deterministic else 'hedged'
        api = 'verify_message_with_context' if with_context else 'verify_message'
        description = (f'ML-DSA-{level} {api} {kind} signature {key.name}, '
                       f'{describe_bytes(message, "message")}')
        if with_context:
            description += ', ' + describe_bytes(context, 'context')
        yield new_case(description, 'mldsa_verify_vector',
                       [str(level), alg, str(int(with_context)),
                        hex_arg(key.public), hex_arg(message), hex_arg(context),
                        hex_arg(signature)],
                       [mldsa_dependency(level)])


def gen_verify_signature_length() -> Iterator[test_case.TestCase]:
    key = MLDSA_KEYS[44][0]
    signature = key.sign(MESSAGE, b'', deterministic=True)
    for length, name in [(0, 'empty signature'),
                         (len(signature) - 1, 'signature one byte short'),
                         (len(signature) + 1, 'signature one byte long')]:
        yield new_case(f'ML-DSA-44 verify rejected: {name}',
                       'mldsa_verify_signature_length',
                       ['44', hex_arg(key.public), hex_arg(MESSAGE),
                        hex_arg(b''), hex_arg(signature), str(length),
                        'PSA_ERROR_INVALID_SIGNATURE'],
                       [mldsa_dependency(44)])


def gen_all() -> Iterator[test_case.TestCase]:
    """All cases; the ones with short data lines first."""
    yield from gen_output_sizes()
    for level in MLDSA:
        yield from gen_sign_deterministic(level)
    for level in MLDSA:
        yield from gen_mldsa_checks(level)
    yield from gen_mldsa_common()
    for bits in MLKEM:
        yield from gen_mlkem_checks(bits)
    yield from gen_coexistence()
    yield from gen_public_keys()
    yield from gen_mlkem_decapsulate()
    for level in MLDSA:
        yield from gen_verify(level)
    yield from gen_verify_signature_length()


def check_upstream_vectors() -> int:
    """Compare the ML-DSA-87 vectors with the upstream dilithium-py data."""
    with open(UPSTREAM_MLDSA_DATA, encoding='utf-8') as data_file:
        lines = data_file.read().split('\n')
    upstream = {}
    for description, call in zip(lines, lines[2:]):
        if description.startswith('MLDSA-87 '):
            upstream[description] = re.findall(r'"([0-9a-f]*)"', call)
    key1, key2 = MLDSA_KEYS[87]
    expected = {
        'MLDSA-87 export public key from seed key#1': [key1.seed, key1.public],
        'MLDSA-87 export public key from seed key#2': [key2.seed, key2.public],
        'MLDSA-87 sign deterministic key#1':
            [key1.seed, MESSAGE, key1.sign(MESSAGE, b'', True)],
        'MLDSA-87 sign deterministic key#2':
            [key2.seed, MESSAGE, key2.sign(MESSAGE, b'', True)],
        'MLDSA-87 sign deterministic key#1 1000B':
            [key1.seed, LONG_MESSAGE, key1.sign(LONG_MESSAGE, b'', True)],
        'MLDSA-87 verify randomized key#1':
            [key1.public, MESSAGE, key1.sign(MESSAGE, b'', False)],
    }
    mismatches = 0
    for description, values in expected.items():
        if upstream.get(description) != [value.hex() for value in values]:
            print(f'Mismatch with {UPSTREAM_MLDSA_DATA}: {description}')
            mismatches += 1
    print(f'Compared {len(expected)} ML-DSA-87 vectors with the upstream data, '
          f'{mismatches} mismatches.')
    return mismatches


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split('\n', maxsplit=1)[0])
    parser.add_argument('--directory', metavar='DIR',
                        help='Output directory (default: tests/suites)')
    parser.add_argument('--check', action='store_true',
                        help='Also compare the ML-DSA-87 vectors with upstream')
    options = parser.parse_args()
    for package, version in REQUIRED_PACKAGES.items():
        installed = metadata.version(package)
        if installed != version:
            sys.exit(f'{package} {version} is required, {installed} is installed.')
    directory = os.path.abspath(options.directory) if options.directory else None
    build_tree.chdir_to_root()
    if options.check and check_upstream_vectors():
        sys.exit(1)
    filename = os.path.join(directory or 'tests/suites', SUITE + '.data')
    test_case.write_data_file(filename, gen_all())


if __name__ == '__main__':
    main()
