"""Closed Ada runtime representation: no enrollment, GPU calls or ROM publication."""
import hashlib
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from test_rom_formats import synthetic_rom, synthetic_blackwell
from nvidia_vbios.editor import edit, FieldRegistry
from nvidia_vbios.rom import VbiosError, from_bytes, inspect_image, load, normalize
from nvidia_vbios.rom.image import backend
from nvidia_vbios.rom import ada_relocated as A, ada_general as G, _ada_relocation as recipe

ROOT = Path(__file__).resolve().parents[1]


def synthetic_ada_mobile(*, include_efi=True, npds_lengths=(0x6000,), logical_size=0x90000,
                         low=0x78000, adjacent_pointer=False, falcon_in_tail=False):
    """A deterministic layout model of the mobile relocation regions."""
    legacy_length, prefix = 0x10000, bytes(0x200)
    last = legacy_length + sum(npds_lengths)
    vfe, after_vfe = low + 6269, low + 6269 + 28236
    tail_end = after_vfe + 50560
    falcon = tail_end - 0x100 if falcon_in_tail else 0x17000
    view = bytearray(b'\xff' * logical_size)

    def image_header(at, length, kind, final=False):
        sig = 0xAA55 if kind in (0, 3) else 0x4E56
        struct.pack_into('<H', view, at, sig)
        struct.pack_into('<H', view, at + 0x18, 0x40)
        ds = at + 0x40
        view[ds:ds + 4] = b'PCIR' if sig == 0xAA55 else b'NPDS'
        struct.pack_into('<I', view, ds + 4, 0x282010DE)
        struct.pack_into('<H', view, ds + 0x0A, 0x18)
        struct.pack_into('<H', view, ds + 0x10, length // 512)
        view[ds + 0x14:ds + 0x16] = bytes((kind, 0x80 if final else 0))
        view[ds + 0x20:ds + 0x24] = b'NPDE'
        struct.pack_into('<HHH', view, ds + 0x24, 0x100, 0x0B, length // 512)
        view[ds + 0x2A] = 0x80 if final else 0

    image_header(0, legacy_length, 0)
    cursor = legacy_length
    for length in npds_lengths:
        image_header(cursor, length, 0xE0)
        cursor += length
    image_header(last, len(view) - last, 0xE0, True)
    view[0x200:0x20C] = b'\xff\xb8BIT\x00\x00\x00\x0c\x06\x05\x00'
    view[0x20B] = (-sum(view[0x200:0x20C])) & 0xFF
    view[0xA00:0xA0E] = b'95.06.35.00.0F'
    for index, (tid, data, size) in enumerate((('P', 0x400, 252), ('C', 0x600, 44),
                                               ('M', 0x700, 41), ('p', 0x800, 4),
                                               ('i', 0x900, 110))):
        struct.pack_into('<BBHH', view, 0x20C + index * 6, ord(tid), 2, size, data)
        view[data:data + size] = bytes(size)
    view[0x8000:0xF000] = bytes(0x7000)
    for at, value in ((0x705, 0x8000), (0x709, 0x8010), (0x404, low - 0x200),
                      (0x408, low), (0x420, vfe), (0x428, after_vfe),
                      (0x4C8, after_vfe + 0x20), (0x4E8, vfe - 0x10), (0x800, falcon)):
        struct.pack_into('<I', view, at, value)
    # Bound the last Falcon descriptor before any intermediate image checksum.
    struct.pack_into('<I', view, 0x40C, 0x32000)
    if adjacent_pointer:
        struct.pack_into('<I', view, 0x400, low - 0x20)
    view[low - 0x200:low - 0x200 + 6] = bytes((0x11, 12, 100, 0, 0, 5))
    view[low:vfe] = b'\x11' * (vfe - low)
    view[vfe - 0x10:vfe - 0x0C] = bytes((0x10, 0x10, 0, 0))
    view[vfe:after_vfe] = b'\x22' * (after_vfe - vfe)
    view[vfe:vfe + 8] = bytes((0x30, 11, 0x19, 0, 0x19, 0, 0, 0))
    view[after_vfe:tail_end] = b'\x33' * (tail_end - after_vfe)
    view[falcon:falcon + 6] = bytes((1, 6, 6, 3, 0, 0))
    for index, (app, addr) in enumerate(((1, 0x18000), (0x45, 0x20000), (0x85, 0x31000))):
        struct.pack_into('<BBI', view, falcon + 6 + 6 * index, app, 0, addr)
    view[0x20000:0x31000] = b'\xa5' * 0x11000
    struct.pack_into('<II', view, 0x20000, 0x301, 0x10000)
    view[0x31000:0x32000] = b'\x42' * 0x1000
    start = 0
    for length in (legacy_length, *npds_lengths, len(view) - last):
        end = start + length
        view[end - 1] = 0
        view[end - 1] = (-sum(view[start:end])) & 0xFF
        start = end
    if not include_efi:
        return prefix + bytes(view)
    # Construct a source ROM with an IFR prefix and an EFI image. BIT table
    # pointers retain their logical (EFI-stripped) addresses.
    efi = bytearray(512)
    struct.pack_into('<H', efi, 0, 0xAA55)
    struct.pack_into('<H', efi, 0x18, 0x40)
    efi[0x40:0x44] = b'PCIR'
    struct.pack_into('<I', efi, 0x44, 0x282010DE)
    struct.pack_into('<H', efi, 0x4A, 0x18)
    struct.pack_into('<H', efi, 0x50, 1)
    efi[0x54:0x56] = bytes((3, 0x80))
    efi[-1] = (-sum(efi)) & 0xFF
    return prefix + bytes(view[:legacy_length]) + efi + bytes(view[legacy_length:])


class RelocationScopeTests(unittest.TestCase):
    def test_mobile_fwsec_relocation_preserves_production_and_fits_registry(self):
        bank = synthetic_ada_mobile()
        pins = recipe.derive_pins(bank, 0x200)
        self.assertTrue(pins['mobile'])
        self.assertEqual(pins['dest_tail'], 0x20000)
        plan = recipe.plan_for(bank, pins)
        payload = recipe.render(plan, bank)
        proof = recipe.verify_payload(bank, payload, pins)
        self.assertEqual(proof['host_parser_skip'], 0)
        self.assertEqual(proof['gsp_bytes'], len(payload))
        self.assertLessEqual(len(payload), recipe.RECEIVER_LIMIT)
        self.assertTrue(proof['fwsec_dbg_reclaimed'])
        self.assertEqual(payload[0x1700C:0x17012], bytes(6))
        self.assertEqual(payload[0x17012:0x17018], plan['view'][0x17012:0x17018])
        self.assertEqual(payload[0x31000:0x32000], plan['view'][0x31000:0x32000])
        self.assertEqual(recipe.u32(payload, 0x428), 0x20000)
        self.assertTrue(proof['checksums_zero'])

    def test_mobile_moves_falcon_table_and_clears_relocated_debug_entry(self):
        bank = synthetic_ada_mobile(falcon_in_tail=True)
        pins = recipe.derive_pins(bank, 0x200)
        plan = recipe.plan_for(bank, pins)
        payload = recipe.render(plan, bank)
        proof = recipe.verify_payload(bank, payload, pins)
        fwsec = plan['fwsec']
        original = recipe.u32(plan['view'], plan['tokens']['p']['data'])
        expected = pins['dest_tail'] + original - plan['regions']['r_tail'][0]
        self.assertEqual(recipe.u32(payload, plan['tokens']['p']['data']), expected)
        self.assertEqual(payload[expected + 12:expected + 18], bytes(6))
        self.assertEqual(payload[expected + 18:expected + 24],
                         plan['view'][original + 18:original + 24])
        self.assertEqual(payload[0x31000:0x32000], plan['view'][0x31000:0x32000])
        self.assertEqual(fwsec['table_out'][0], expected)
        self.assertTrue(proof['checksums_zero'])

    def test_mobile_export_accepts_efi_less_and_additional_npds_images(self):
        bank = synthetic_ada_mobile(include_efi=False, npds_lengths=(0x25000, 0x2000),
                                    adjacent_pointer=True)
        image = from_bytes(bank)
        self.assertIsNone(backend(image).efi)
        self.assertTrue(inspect_image(image)['integrity']['valid'])
        self.assertEqual(normalize(image).blob, bank)
        result = normalize(image, representation=G.REPRESENTATION)
        pins = recipe.derive_pins(bank, 0x200)
        proof = recipe.verify_payload(bank, result.blob, pins)
        self.assertEqual([item['type'] for item in proof['chain']], [0, 0xE0, 0xE0, 0xE0])
        self.assertTrue(proof['checksums_zero'])
        self.assertEqual(recipe.u32(result.blob, 0x400), 0x78000 - 0x20)
        self.assertEqual(result.blob[0x31000:0x32000], bank[0x31200:0x32200])

    def test_mobile_export_keeps_already_fitting_chain(self):
        bank = synthetic_ada_mobile(include_efi=False, logical_size=0x80000, low=0x60000)
        result = normalize(from_bytes(bank), representation=G.REPRESENTATION)
        self.assertEqual(result.blob, bank[0x200:])

    def test_mobile_fwsec_relocation_refuses_overlapping_slot(self):
        bank = bytearray(synthetic_ada_mobile())
        # Shorten the debug slot by moving the next Falcon descriptor into it.
        production_pointer = 0x200 + 0x200 + 0x17012 + 2
        struct.pack_into('<I', bank, production_pointer, 0x22000)
        with self.assertRaises(recipe.RelocationError):
            pins = recipe.derive_pins(bank, 0x200)
            recipe.plan_for(bank, pins)


    def test_ordinary_normalization_and_editing_remain_unchanged(self):
        image = from_bytes(synthetic_rom(copies=2))
        before = normalize(image)
        self.assertEqual(before.blob, image.blob[512:11776])
        self.assertEqual(normalize(before).blob, before.blob)
        self.assertTrue(inspect_image(image)['capabilities']['edit']['status'] == 'supported')
        self.assertTrue(edit(image, {'power_min_w': 1}).manifest['integrity']['valid'])
        blackwell = from_bytes(synthetic_blackwell())
        self.assertIs(normalize(blackwell), blackwell)
        with self.assertRaises(VbiosError) as exc:
            normalize(blackwell, representation=A.REPRESENTATION)
        self.assertEqual(exc.exception.code, 'UNREVIEWED_RELOCATION_SOURCE')

    def test_explicit_selector_rejects_unreviewed_source_and_unknown_names(self):
        image = from_bytes(synthetic_rom())
        with self.assertRaises(VbiosError) as exc:
            normalize(image, representation=A.REPRESENTATION)
        self.assertEqual(exc.exception.code, 'UNREVIEWED_RELOCATION_SOURCE')
        for name in ('ada-relocated-v3', 'raw', '', {'name': A.REPRESENTATION}):
            with self.subTest(name=name), self.assertRaises(VbiosError) as exc:
                normalize(image, representation=name)
            self.assertEqual(exc.exception.code, 'UNKNOWN_REPRESENTATION')
        with self.assertRaises(VbiosError) as exc:
            normalize(b'not BiosImage', representation=A.REPRESENTATION)
        self.assertEqual(exc.exception.code, 'INVALID_IMAGE')

    def test_generic_no_efi_chains_remain_unsupported_even_with_correct_checksums(self):
        source = synthetic_rom()
        # Remove the intact EFI image. Remaining bounded images keep their checksums.
        blob = source[:512 + 2048] + source[512 + 2560:]
        image = from_bytes(blob, 'ada-relocated-v1.rom')
        report = inspect_image(image)
        self.assertTrue(all(item['checksum'] == 0 for item in report['integrity']['image_checksums']))
        self.assertIsNone(report['format'])
        self.assertIsNot(report['integrity']['valid'], True)
        self.assertEqual(report['capabilities']['normalize']['status'], 'unsupported')
        for representation in (None, A.REPRESENTATION):
            with self.subTest(representation=representation), self.assertRaises(VbiosError):
                normalize(image, representation=representation)
        with self.assertRaises(VbiosError):
            backend(image)

    def test_experimental_general_selector_refuses_unverifiable_sources_cleanly(self):
        for blob, code in ((synthetic_rom(), 'RELOCATION_VERIFICATION_FAILED'),
                           (synthetic_rom(copies=2), 'RELOCATION_VERIFICATION_FAILED'),
                           (synthetic_rom(family='ampere'), 'UNREVIEWED_RELOCATION_SOURCE'),
                           (synthetic_blackwell(), 'UNREVIEWED_RELOCATION_SOURCE')):
            with self.subTest(code=code, size=len(blob)), self.assertRaises(VbiosError) as exc:
                normalize(from_bytes(blob), representation=G.REPRESENTATION)
            self.assertEqual(exc.exception.code, code)

    def test_signature_rule_tolerates_only_preexisting_headerless_signatures(self):
        view = bytearray(0x1000)
        view[0x400:0x402] = b'\x55\xaa'                    # pre-existing, no PCIR header
        new = bytearray(view)
        self.assertEqual(recipe.unexpected_signatures(view, new, (), True), ([], [0x400]))
        self.assertEqual(recipe.unexpected_signatures(view, new, (), False), ([0x400], []))
        new[0x600:0x602] = b'\x55\xaa'                     # new in the relocated view
        self.assertEqual(recipe.unexpected_signatures(view, new, (), True), ([0x600], [0x400]))
        for side in ('source', 'relocated'):                # a PCI image is never tolerated
            source, relocated = bytearray(view), bytearray(view)
            pci = source if side == 'source' else relocated
            pci[0x418], pci[0x420:0x424] = 0x20, b'PCIR'
            with self.subTest(side=side):
                self.assertEqual(recipe.unexpected_signatures(source, relocated, (), True), ([0x400], []))
        vn = bytearray(view)
        vn[0x400:0x402] = b'VN'                             # VN: only inside the legacy image (before 0x800)
        self.assertEqual(recipe.unexpected_signatures(vn, vn, (), True), ([0x400], []))
        self.assertEqual(recipe.unexpected_signatures(vn, vn, (0x400,), True), ([], []))
        self.assertEqual(recipe.unexpected_signatures(vn, vn, (0x800,), True), ([], [0x400]))
        self.assertEqual(recipe.unexpected_signatures(vn, vn, (0x800,), False), ([0x400], []))
        self.assertEqual(recipe.unexpected_signatures(vn, vn, (0x200,), True), ([0x400], []))
        self.assertEqual(recipe.unexpected_signatures(view, vn, (0x800,), True), ([0x400], []))
        for name in (b'NPDS', b'PCIR'):                     # a header behind it is never tolerated
            for side in ('source', 'relocated'):
                source, relocated = bytearray(vn), bytearray(vn)
                image = source if side == 'source' else relocated
                image[0x418], image[0x420:0x424] = 0x20, name
                with self.subTest(header=name, side=side):
                    self.assertEqual(recipe.unexpected_signatures(source, relocated, (0x800,), True), ([0x400], []))

    def test_recognition_has_no_name_size_or_caller_registry_shortcut(self):
        impostor = from_bytes(bytes(A.PAYLOAD_SIZE), A.REPRESENTATION)
        self.assertIsNone(A.recognize_payload(impostor.blob))
        self.assertIsNone(inspect_image(impostor)['format'])
        self.assertEqual(A.PAYLOAD_SIZE - A.HOST_SKIP, A.GSP_BYTES)
        self.assertLessEqual(A.GSP_BYTES, 512 * 1024)
        self.assertGreater(A.PAYLOAD_SIZE, 512 * 1024)


if __name__ == '__main__':
    unittest.main()
