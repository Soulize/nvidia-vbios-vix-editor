"""Pure Ada relocation recipe (plan, render and verification functions only).

The original offline recipe accounts for every output byte and narrows the
reference-scan claim: the pinned set does not exclude an interior-field pointer.
Only its pure plan/render/verification functions are kept here; no CLI,
filesystem access, external repository import or hardware operation is retained.
The public ada_relocated adapter further pins exact inputs and output. This
recipe does not establish support for arbitrary Ada images or driver versions.
NVIDIA nvgpu bios.h layout references in the original recipe are MIT licensed.

Layout facts reach plan_for/render/verify_payload as a pins dict. reviewed_pins()
returns the REVIEWED constants below (ada-relocated-v1, byte-identical output).
derive_pins() re-derives the same facts from the bank itself for the experimental
ada-relocated-v2; its 'general' flag enables the stricter checks that replace the
reviewed scan digest and fixed-offset value probes.
"""
import hashlib
import struct

SCHEMA = 'nvidia-vbios-ada-relocation-candidate/v1'
ARCHIVE_SIZE = 2048000
BANK_SIZE = 0xE0000
LEGACY_START = 0x9400
RECEIVER_LIMIT = 0x80000           # AD10x fresh-image capacity in the audited receivers
PCI_ID = 0x28B010DE                # 10de:28b0, PCI config dword order
VFE_ENTRY_SIZE = 0x19
TAIL_PAD_COPY = 0x40               # trailing 0xFF bytes copied after the last table

CHAIN_TYPES = [0x00, 0x03, 0xE0, 0xE0]  # legacy, EFI, two NPDS images

# Reviewed layout facts. Region boundaries are re-derived and must match these.
REVIEWED = {
    'r_low': (0x78B8F, 0x7A40C),
    'vfe': (0x7A40C, 0x81258),
    'r_tail': (0x81258, 0x8505B),
    'zero_area': (0x829D, 0xF114),   # zero bytes between legacy x86 code blocks
    'reserved_zero_tables': (0x829D, 0x82A9),   # BIT M targets inside the zero area
}
DEST_LOW = 0x9980                  # leaves 0x16D7 bytes after the last M zero table
DEST_TAIL = 0xB200
DEST_END_MARGIN = 0x80             # minimum distance to the following x86 code
DEST_GAP = DEST_LOW - REVIEWED['reserved_zero_tables'][1]   # 0x16D7 kept free after the M zero tables
DEST_ALIGN = 0x100                 # DEST_TAIL = DEST_LOW + R_LOW rounded up (0xB1FD -> 0xB200)
LAPTOP_TABLE = 0xC8                # P pointer set on every Ada laptop image of the corpus, on no desktop one

# Experimental GeForce mobile relocation layout, based on SimphiweGithub's
# v2.3-ada-exp implementation (GPL-3.0), commit 2bc5e2d:
# https://github.com/SimphiweGithub/Nvidia-RTX-Mobile-210MHz-Fix/commit/2bc5e2d5417c2a728617991dab2084d29608ef39
ADA_MOBILE_DEVICES = frozenset((0x2717, 0x2757, 0x27A0, 0x27E0, 0x2820,
                               0x2860, 0x28A0, 0x28A1, 0x28E0, 0x28E1))
MOBILE_TOKEN_MINIMUMS = {'P': 0xEC, 'C': 4, 'M': 9, 'p': 4, 'i': 0x6E}

# Pointer fields (token, byte offsets). Every other 32-bit value was classified.
POINTER_FIELDS = {
    'P': ('all', 2, 252), 'C': ('all', 2, 44), 'M': ('from5', 2, 41),
    'p': ((0,), 2, 4), 'i': ((0x60, 0x6A), 2, 110),
}

# primary-bank SHA256 -> (label, reviewed scan digest, expected TGP max mW, REL max uV)
REVIEWED_INPUTS = {
    'aaf1abb66575d9e36fdf7955d5d86c9b0cf54e3e78dd0d419e0816411c2cb627':
        ('persistent-v1 bank: TGP max 100 W, NVVDD REL 1.100 V',
         '3ef887a93a98bb36236ff8ff130acb6eecb674752fb0c7f4c773672c0cb17414', 100000, 1100000.0),
    'fb20a772e21b292b4714f9c395af68c66c8d374c9a373141c9cb435a1c43a4e1':
        ('clock-ranges-v2 bank: GPC max +1500, memory min -5000 MHz; booted on hardware',
         '3ef887a93a98bb36236ff8ff130acb6eecb674752fb0c7f4c773672c0cb17414', 100000, 1100000.0),
}


class RelocationError(Exception):
    pass


class DoesNotFit(RelocationError):
    """The tables that must move do not fit the free legacy area or the receiver."""


class LaptopDoesNotFit(DoesNotFit):
    """DoesNotFit on a laptop image: its laptop-only performance tables are part of what must move."""


def u16(b, at):
    return struct.unpack_from('<H', b, at)[0]


def u32(b, at):
    return struct.unpack_from('<I', b, at)[0]


def walk_chain(bank, start=LEGACY_START, *, source=False):
    """Follow PCIR/NPDS images and NPDE lengths/last flags like the host loader."""
    images, at = [], start
    while True:
        if at + 0x1A > len(bank):
            raise RelocationError(f'image header outside bank at {at:#x}')
        sig = u16(bank, at)
        if sig not in (0xAA55, 0x4E56):
            raise RelocationError(f'unexpected ROM signature {sig:#06x} at {at:#x}')
        ds = at + u16(bank, at + 0x18)
        if bank[ds:ds + 4] != (b'PCIR' if sig == 0xAA55 else b'NPDS'):
            raise RelocationError(f'missing PCI data structure for image at {at:#x}')
        blocks, last = u16(bank, ds + 0x10), bool(bank[ds + 0x15] & 0x80)
        npde = (ds + u16(bank, ds + 0x0A) + 0xF) & ~0xF
        if bank[npde:npde + 4] == b'NPDE' and u16(bank, npde + 4) in (0x100, 0x101):
            blocks = u16(bank, npde + 8)
            if u16(bank, npde + 6) >= 0x0B:
                last = bool(bank[npde + 0x0A] & 0x80)
        else:
            npde = None
        if not blocks or at + blocks * 512 > len(bank):
            raise RelocationError(f'invalid image length at {at:#x}')
        images.append(dict(start=at, length=blocks * 512, type=bank[ds + 0x14], sig=sig,
                           ds=ds, npde=npde, last=last))
        at += blocks * 512
        # A source mobile GOP can mark itself last even though NPDS images follow.
        mobile_gop = (source and images[-1]['type'] == 3
                      and u32(bank, images[0]['ds'] + 4) >> 16 in ADA_MOBILE_DEVICES)
        if last and not mobile_gop:
            return images


def logical_view(bank, images):
    """GSP table address space: legacy image followed by E0 images, EFI skipped."""
    legacy = images[0]
    if legacy['type'] != 0 or legacy['sig'] != 0xAA55:
        raise RelocationError('chain does not start with the legacy image')
    ext = [i for i in images[1:] if i['type'] == 0xE0]
    if not ext:
        raise RelocationError('no NVIDIA E0 expansion image')
    bias = (ext[0]['start'] - legacy['start']) - legacy['length']
    if any(b['start'] != a['start'] + a['length'] for a, b in zip(ext, ext[1:])):
        raise RelocationError('E0 images are not contiguous')
    view = bank[legacy['start']:legacy['start'] + legacy['length']]
    view += bank[ext[0]['start']:ext[-1]['start'] + ext[-1]['length']]
    return bytes(view), bias, legacy['length']


def source_layout(bank, legacy_start):
    """Return a source chain and its EFI-stripped logical address space."""
    images = walk_chain(bank, legacy_start, source=True)
    pci_id = u32(bank, images[0]['ds'] + 4)
    if pci_id & 0xFFFF != 0x10DE:
        raise RelocationError('legacy image is not an NVIDIA image')
    mobile = pci_id >> 16 in ADA_MOBILE_DEVICES
    types = [image['type'] for image in images]
    if mobile:
        expansions = images[2:] if types[1:2] == [3] else images[1:]
        if (not 2 <= len(expansions) <= 7
                or any(image['type'] != 0xE0 or image['sig'] != 0x4E56 for image in expansions)):
            raise RelocationError('expected legacy, optional EFI and two or more NVIDIA NPDS images')
    elif types != CHAIN_TYPES:
        raise RelocationError('chain is not legacy + EFI + two NPDS images')
    view, bias, legacy_length = logical_view(bank, images)
    return images, view, bias, legacy_length, pci_id, mobile


def image_body_bounds(view, image):
    """Bound image data by its actual ROM, PCI/NPDS and NPDE headers and checksum."""
    ds, npde = image['ds'], image['npde']
    body = max(image['start'] + 0x1A, ds + max(0x18, u16(view, ds + 0x0A)))
    if npde is not None:
        body = max(body, npde + max(0x0B, u16(view, npde + 6)))
    return body, image['start'] + image['length'] - 1


def parse_bit(view, legacy_length):
    at = view.find(b'\xff\xb8BIT\x00', 0, legacy_length)
    if at < 0 or view.find(b'\xff\xb8BIT\x00', at + 1, legacy_length) >= 0:
        raise RelocationError('expected exactly one BIT header in the legacy image')
    hs, ts, count = view[at + 8:at + 11]
    if hs < 12 or ts < 6 or at + hs + count * ts > legacy_length:
        raise RelocationError('BIT token directory exceeds the legacy image')
    tokens = {}
    for k in range(count):
        tid, version, size, ptr = struct.unpack_from('<BBHH', view, at + hs + k * ts)
        tokens[chr(tid)] = dict(version=version, size=size, data=ptr)
    return at, tokens


def pointer_sites(tokens, legacy_length=None):
    sites = {}
    for tid, (offsets, version, size) in POINTER_FIELDS.items():
        token = tokens.get(tid)
        if not token or token['version'] != version:
            raise RelocationError(f'BIT token {tid} differs from the reviewed layout')
        if legacy_length is None:
            if token['size'] != size:
                raise RelocationError(f'BIT token {tid} differs from the reviewed layout')
        else:
            size = token['size']
            if (size < MOBILE_TOKEN_MINIMUMS[tid] or (tid == 'p' and size != 4)
                    or not token['data'] or token['data'] + size > legacy_length):
                raise RelocationError(f'BIT token {tid} has an invalid Ada mobile layout')
        if offsets == 'all':
            offsets = range(0, size - 3, 4)
        elif offsets == 'from5':
            offsets = range(5, size - 3, 4)
        for off in offsets:
            sites[token['data'] + off] = f'{tid}+{off:#x}'
    return sites


def derive_regions(view, tokens, expected=None):
    """Re-derive the moved regions from table headers and BIT pointers."""
    p = tokens['P']['data']

    def ptr(off):
        return u32(view, p + off)

    rammap, tweak, vfe, after_vfe, before_vfe = ptr(0x04), ptr(0x08), ptr(0x20), ptr(0x28), ptr(0xE8)
    if not (0 < rammap < tweak < vfe < after_vfe < len(view)
            and rammap + 6 <= len(view) and 0 < before_vfe < vfe
            and before_vfe + 4 <= len(view) and vfe + 8 <= len(view)):
        raise RelocationError('invalid Ada performance table boundaries')
    if view[rammap] != 0x11:
        raise RelocationError('memory clock table version differs')
    hdr, length, ssz, snr, cnt = view[rammap + 1:rammap + 6]
    if rammap + hdr + cnt * (length + snr * ssz) != tweak:
        raise RelocationError('memory clock table does not end at the memory tweak table')
    hs, es, cnt = view[before_vfe + 1:before_vfe + 4]
    if before_vfe + hs + es * cnt != vfe:
        raise RelocationError('the table before VFE does not end at the VFE table')
    if view[vfe] != 0x30 or view[vfe + 2] != VFE_ENTRY_SIZE or view[vfe + 4] != VFE_ENTRY_SIZE:
        raise RelocationError('VFE header differs from the reviewed 3x layout')
    if (after_vfe - vfe - view[vfe + 1]) % VFE_ENTRY_SIZE:
        raise RelocationError('VFE region is not a whole number of entries')
    end = len(view) - 1                      # last byte of the final image is its checksum
    content_end = end
    while content_end > after_vfe and view[content_end - 1] == 0xFF:
        content_end -= 1
    if content_end <= after_vfe:
        raise RelocationError('missing Ada performance table tail')
    regions = dict(r_low=(tweak, vfe), vfe=(vfe, after_vfe), r_tail=(after_vfe, content_end))
    for name, value in regions.items():
        if expected is not None and value != expected[name]:
            raise RelocationError(f'derived {name} {value} differs from the reviewed layout')
    return regions


def scan_references(view, sites, lo, hi):
    """Every 32-bit little-endian value in [lo, hi) that is not a known pointer field."""
    found = []
    for at in range(len(view) - 3):
        value = u32(view, at)
        if lo <= value < hi and at not in sites:
            found.append((at, value))
    return found


def classify(view, sites, tokens, found, regions, ucode=None):
    """Reject any unexplained reference to a structure start or region boundary."""
    starts = {u32(view, s) for s in sites} - {0}
    boundaries = {a for pair in regions.values() for a in pair}
    if ucode is None:
        falcon = u32(view, tokens['p']['data'])
        descriptors = [u32(view, falcon + 6 + k * 6 + 2) for k in range(view[falcon + 3])]
        ucode = (min(d for d in descriptors if d), min(s for s in starts if s > max(descriptors)))
    suspicious, counts = [], dict(ucode_body=0, mid_structure=0)
    for at, value in found:
        if ucode[0] <= at < ucode[1]:
            counts['ucode_body'] += 1
        elif value in starts or value in boundaries:
            suspicious.append((at, value))
        else:
            counts['mid_structure'] += 1
    digest = hashlib.sha256(b''.join(struct.pack('<II', a, v) for a, v in found)).hexdigest()
    return dict(counts=counts, total=len(found), digest=digest, ucode_area=list(ucode),
                suspicious=[dict(site=a, value=v) for a, v in suspicious],
                note='classified by location only; values inside structures were reviewed manually as data',
                candidates=[[a, v] for a, v in found])


def relocate_address(value, regions, dest_low, dest_tail):
    (low0, low1), (vfe0, vfe1), (tail0, tail1) = regions['r_low'], regions['vfe'], regions['r_tail']
    if low0 <= value < low1:
        return value - low0 + dest_low
    if vfe0 <= value < vfe1:
        return value - (vfe0 - low0)
    if tail0 <= value < tail1:
        return value - tail0 + dest_tail
    return value


def host_parser(image, pci_id=PCI_ID):
    """Python port of kgspVbiosOverrideFindLegacy from the per-GPU loader patch."""
    found, selected = 0, None
    for off in range(0, len(image) - 0x200 + 1, 0x200):
        if image[off] != 0x55 or image[off + 1] != 0xAA:
            continue
        rel = u16(image, off + 0x18)
        if rel > len(image) - off - 0x18:
            continue
        pcir = off + rel
        if image[pcir:pcir + 4] != b'PCIR' or image[pcir + 0x14] != 0:
            continue
        length = u16(image, pcir + 0x10) * 512
        if (u32(image, pcir + 4) != pci_id or not length or length > len(image) - off
                or rel > length or length - rel < 0x18):
            return None
        found += 1
        if sum(image[off:off + length]) & 0xFF or found != 1:
            return None
        selected = off
    return selected if found == 1 else None


def reviewed_pins(bank):
    """The REVIEWED layout facts for one reviewed primary bank (ada-relocated-v1)."""
    if len(bank) != BANK_SIZE:
        raise RelocationError('expected the 917,504-byte primary bank')
    digest = hashlib.sha256(bank).hexdigest()
    if digest not in REVIEWED_INPUTS:
        raise RelocationError(f'primary bank {digest} is not a reviewed input')
    label, pinned_scan, tgp_expected, rel_expected = REVIEWED_INPUTS[digest]
    return dict(label=label, general=False, legacy_start=LEGACY_START, pci_id=PCI_ID,
                regions={name: REVIEWED[name] for name in ('r_low', 'vfe', 'r_tail')},
                zero_area=REVIEWED['zero_area'], reserved_zero_tables=REVIEWED['reserved_zero_tables'],
                dest_low=DEST_LOW, dest_tail=DEST_TAIL, tail_pad=TAIL_PAD_COPY,
                scan_digest=pinned_scan, probes=(tgp_expected, rel_expected))


def mobile_fwsec_layout(view, tokens, sites, regions, legacy_length):
    """Locate and bound the experimental FWSEC_DBG destination from BIT[p].

    Production-fused retail Ada uses FWSEC_PROD (0x85), not FWSEC_DBG (0x45).
    Require both descriptors, preserve all other Falcon entries and constrain
    the reclaimed slot to the space ending at the next Falcon descriptor.
    This is an offline layout check, not a live driver acceptance test.
    """
    moved_start = regions['r_low'][0]
    falcon = u32(view, tokens['p']['data'])
    # The Falcon directory itself may be among the performance tables that move.
    if not 0 < falcon <= len(view) - 6:
        raise RelocationError('invalid BIT[p] Falcon table pointer')
    header_size, entry_size, count = view[falcon + 1:falcon + 4]
    table_end = falcon + header_size + entry_size * count
    if header_size < 6 or entry_size < 6 or not 0 < count <= 64 or table_end > len(view) - 1:
        raise RelocationError('invalid BIT[p] Falcon table layout')
    apps, descriptors = {}, []
    for index in range(count):
        entry = falcon + header_size + index * entry_size
        app_id, descriptor = view[entry], u32(view, entry + 2)
        if app_id and descriptor:
            if not 0 < descriptor < moved_start:
                raise RelocationError('Falcon descriptor lies outside the retained firmware area')
            descriptors.append(descriptor)
        if app_id in (0x45, 0x85):
            if app_id in apps or not descriptor:
                raise RelocationError('duplicate or missing FWSEC descriptor')
            apps[app_id] = (entry, descriptor)
    if set(apps) != {0x45, 0x85}:
        raise RelocationError('expected distinct FWSEC_DBG and FWSEC_PROD descriptors')
    debug_entry, debug_start = apps[0x45]
    production_entry, production_start = apps[0x85]
    targets = {u32(view, site) for site in sites}
    ucode_end = min((target for target in targets if target > max(descriptors)), default=moved_start)
    debug_end = min((target for target in descriptors if target > debug_start), default=0)
    production_end = min((target for target in descriptors if target > production_start), default=ucode_end)
    if not (legacy_length <= debug_start < debug_end <= min(RECEIVER_LIMIT, moved_start)
            and legacy_length <= production_start < production_end <= moved_start
            and debug_start + 0x2C <= debug_end
            and descriptors.count(debug_start) == 1):
        raise RelocationError('invalid FWSEC descriptor bounds')
    header, stored = u32(view, debug_start), u32(view, debug_start + 4)
    if not header & 1 or (header >> 8) & 0xFF != 3 or debug_start + 0x2C + stored > debug_end:
        raise RelocationError('FWSEC_DBG is not a bounded version-3 Falcon descriptor')
    if (falcon < debug_end and debug_start < table_end
            or production_start < debug_end and debug_start < production_end):
        raise RelocationError('FWSEC_DBG overlaps retained Falcon data')
    return dict(slot=(debug_start, debug_end), table=(falcon, table_end),
                entry=(debug_entry, debug_entry + entry_size),
                production=(production_start, production_end),
                production_entry=(production_entry, production_entry + entry_size),
                descriptors=descriptors, ucode=(min(descriptors), ucode_end))


def derive_pins(bank, legacy_start):
    """Experimental (ada-relocated-v2): derive every layout fact from this bank alone.

    The rules reproduce the REVIEWED values on the reviewed input: regions come from
    the table chain, the zero area is the legacy zero run that holds the BIT M zero
    tables, DEST_LOW keeps DEST_GAP free after them, DEST_TAIL follows R_LOW on a
    DEST_ALIGN boundary, and the copied tail padding is limited to the 0xFF bytes
    present before the image checksum. There is no scan digest or value probe.
    """
    _, view, _, legacy_length, pci_id, mobile = source_layout(bank, legacy_start)
    mobile = mobile and len(view) > RECEIVER_LIMIT
    _, tokens = parse_bit(view, legacy_length)
    sites = pointer_sites(tokens, legacy_length if mobile else None)
    regions = derive_regions(view, tokens)
    targets = sorted({u32(view, s) for s, name in sites.items() if name.startswith('M+')})
    zero_tables = [t for t in targets if 0 < t < legacy_length and view[t] == 0]
    if not zero_tables:
        raise RelocationError('no BIT M zero table anchors a legacy zero area')
    zero0 = zero1 = zero_tables[0]
    while zero0 > 0 and view[zero0 - 1] == 0:
        zero0 -= 1
    while zero1 < legacy_length and view[zero1] == 0:
        zero1 += 1
    reserved = [t for t in zero_tables if t < zero1]
    dest_low = reserved[-1] + DEST_GAP
    low_size = regions['r_low'][1] - regions['r_low'][0]
    dest_tail = -(-(dest_low + low_size) // DEST_ALIGN) * DEST_ALIGN
    fwsec = mobile_fwsec_layout(view, tokens, sites, regions, legacy_length) if mobile else None
    if fwsec is not None:
        dest_tail = fwsec['slot'][0]
    return dict(label='layout derived from this image (experimental)', general=True,
                mobile=mobile, fwsec=fwsec,
                legacy_start=legacy_start, pci_id=pci_id, regions=regions, zero_area=(zero0, zero1),
                reserved_zero_tables=(reserved[0], reserved[-1]), dest_low=dest_low, dest_tail=dest_tail,
                tail_pad=min(TAIL_PAD_COPY, len(view) - 1 - regions['r_tail'][1]),
                scan_digest=None, probes=None)


def general_checks(view, tokens, sites, regions, ucode, legacy_length, npds_length, windows, descriptors=None):
    """Evidence that replaces the reviewed scan digest when the pins are derived.

    Refuses referenced data inside a destination window, a falcon ucode descriptor in
    the moved range, and an expansion-relative reference (value + legacy length) to
    a moved structure start anywhere but the first NPDS image. That image's directory
    copies are left unchanged, the assumption ada-relocated-v1 already makes.
    """
    lo, hi = regions['r_low'][0], regions['r_tail'][1]
    pointers = {u32(view, s) for s in sites} - {0}
    referenced = pointers | {token['data'] for token in tokens.values()}
    inside = sorted(t for t in referenced if any(a <= t < b for a, b in windows))
    if inside:
        raise RelocationError(f'destination windows hold referenced data at {[hex(t) for t in inside]}')
    if descriptors is None:
        falcon = u32(view, tokens['p']['data'])
        descriptors = [u32(view, falcon + 6 + k * 6 + 2) for k in range(view[falcon + 3])]
    if any(lo <= descriptor < hi for descriptor in descriptors):
        raise RelocationError('a falcon ucode descriptor points into a moved region')
    starts = {t for t in pointers | {a for pair in regions.values() for a in pair} if lo <= t < hi}
    directory, unexplained = 0, []
    for at in range(len(view) - 3):
        if u32(view, at) + legacy_length in starts and at not in sites and not ucode[0] <= at < ucode[1]:
            if legacy_length <= at < legacy_length + npds_length:
                directory += 1
            else:
                unexplained.append(dict(site=at, value=u32(view, at)))
    if unexplained:
        raise RelocationError(f'unexplained expansion-relative references to moved structures: {unexplained[:8]}')
    return dict(expansion_relative_directory_entries=directory, destination_windows=[list(w) for w in windows])


def unexpected_signatures(view, new, image_starts, tolerate_preexisting=False):
    """512-byte aligned 55AA/VN signatures in the relocated view that start no chain image.

    With tolerate_preexisting (derived pins only), a 55AA signature is accepted when
    the source view has it at the same offset and neither copy leads to a PCIR header.
    A VN signature is accepted the same way, with neither copy leading to a PCIR or
    NPDS header, only inside the legacy image (before the first listed image start):
    x86 code in the RTX 4090 95.02.18 legacy image compares a word with 'VN' there.
    """
    def header(blob, at, names):
        return at + 0x1A <= len(blob) and blob[at + u16(blob, at + 0x18):][:4] in names
    legacy_end = min(image_starts, default=0)
    found, tolerated = [], []
    for o in range(0x200, len(new), 0x200):
        signature = new[o:o + 2]
        if signature not in (b'\x55\xaa', b'VN') or o in image_starts:
            continue
        names = (b'PCIR',) if signature == b'\x55\xaa' else (b'PCIR', b'NPDS')
        if (tolerate_preexisting and view[o:o + 2] == signature and (signature == b'\x55\xaa' or o < legacy_end)
                and not header(view, o, names) and not header(new, o, names)):
            tolerated.append(o)
        else:
            found.append(o)
    return found, tolerated


def plan_for(bank, pins=None):
    """Validate a primary bank against layout pins and derive the complete relocation plan.

    Without pins the bank must be a reviewed input and the REVIEWED pins apply.
    """
    if pins is None:
        pins = reviewed_pins(bank)
    images, view, bias, legacy_length, _, _ = source_layout(bank, pins['legacy_start'])
    logical_images = walk_chain(view, 0)
    if [(image['type'], image['length']) for image in logical_images] != [
            (image['type'], image['length']) for image in images if image['type'] != 3]:
        raise RelocationError('EFI-stripped image chain differs from the source chain')
    bit_at, tokens = parse_bit(view, legacy_length)
    mobile = pins.get('mobile', False)
    sites = pointer_sites(tokens, legacy_length if mobile else None)
    regions = derive_regions(view, tokens, pins['regions'])
    fwsec = mobile_fwsec_layout(view, tokens, sites, regions, legacy_length) if mobile else None
    if fwsec != pins.get('fwsec'):
        raise RelocationError('FWSEC layout differs from the derived plan')

    low, vfe = regions['r_low'], regions['vfe']
    tail = (regions['r_tail'][0], regions['r_tail'][1] + pins['tail_pad'])
    zero0, zero1 = pins['zero_area']
    dest_low, dest_tail = pins['dest_low'], pins['dest_tail']
    windows = ((dest_low, dest_low + low[1] - low[0]), (dest_tail, dest_tail + tail[1] - tail[0]))
    if fwsec is not None:
        if not (pins['reserved_zero_tables'][1] < dest_low
                and windows[0][1] <= zero1 - DEST_END_MARGIN):
            raise LaptopDoesNotFit('r_low does not fit the legacy zero area')
        if dest_tail != fwsec['slot'][0] or windows[1][1] > fwsec['slot'][1]:
            raise LaptopDoesNotFit('r_tail does not fit the FWSEC_DBG slot')
        table_start, table_end = fwsec['table']
        if any(a < table_end and table_start < b for a, b in (windows[0], fwsec['slot'])):
            raise RelocationError('source Falcon table overlaps a relocation destination')
    elif not (pins['reserved_zero_tables'][1] < dest_low and windows[0][1] <= dest_tail
              and windows[1][1] <= zero1 - DEST_END_MARGIN):
        kind = LaptopDoesNotFit if u32(view, tokens['P']['data'] + LAPTOP_TABLE) else DoesNotFit
        raise kind(f'destinations do not fit the zero area: {low[1] - low[0] + tail[1] - tail[0]} bytes '
                   f'of tables must move, {zero1 - DEST_END_MARGIN - dest_low} free bytes are available')
    if any(view[zero0:zero1]):
        raise RelocationError('legacy data area is not zero-filled')
    if any(b != 0xFF for b in view[regions['r_tail'][1]:tail[1]]):
        raise RelocationError('copied tail padding is not 0xFF')
    last = logical_images[-1]
    last_logical = last['start']
    if last['npde'] is None:
        raise RelocationError('final NPDS image lacks an NPDE header')
    vfe_end = low[0] + (vfe[1] - vfe[0])
    new_end = last_logical + -(-(vfe_end + 1 - last_logical) // 512) * 512
    if new_end > RECEIVER_LIMIT:
        raise DoesNotFit(f'relocated chain still exceeds the receiver: {new_end:#x}')
    if fwsec is not None:
        last_body, _ = image_body_bounds(view, last)
        if not last_body <= low[0] < vfe_end < new_end <= len(view):
            raise RelocationError('invalid relocated final NPDS boundaries')
        # The reclaimed firmware slot must lie in retained image data.
        # The source Falcon directory can instead reside in a moved region.
        bodies = [image_body_bounds(view, image) for image in logical_images]
        start, end = fwsec['slot']
        if not any(body <= start < end <= min(limit, low[0]) for body, limit in bodies):
            raise RelocationError('FWSEC_DBG destination overlaps an image boundary or metadata')
        table_start, table_end = fwsec['table']
        if not any(body <= table_start < table_end <= limit for body, limit in bodies):
            raise RelocationError('Falcon table crosses a source image boundary')
        if not (table_end <= low[0] or any(
                a <= table_start < table_end <= b for a, b in regions.values())):
            raise RelocationError('Falcon table crosses a relocation region boundary')
        relocated_table = relocate_address(table_start, regions, dest_low, dest_tail)
        table_delta = relocated_table - table_start
        if not 0 < relocated_table < table_end + table_delta <= new_end - 1:
            raise RelocationError('relocated Falcon table lies outside the output')
        # Use the relocated BIT[p] directory offsets for both Falcon entries.
        fwsec = dict(fwsec, table_out=(relocated_table, table_end + table_delta),
                     entry_out=tuple(at + table_delta for at in fwsec['entry']),
                     production_entry_out=tuple(at + table_delta for at in fwsec['production_entry']))

    moved = (low[0], regions['r_tail'][1])
    scan = classify(view, sites, tokens, scan_references(view, sites, *moved), regions,
                    fwsec['ucode'] if fwsec is not None else None)
    if scan['suspicious']:
        raise RelocationError(f'unexplained references to moved structures: {scan["suspicious"]}')
    if pins['scan_digest'] is not None and scan['digest'] != pins['scan_digest']:
        raise RelocationError('reference scan differs from the reviewed result')
    audit_windows = (windows[0], fwsec['slot']) if fwsec is not None else windows
    general = (general_checks(view, tokens, sites, regions, scan['ucode_area'], legacy_length,
                              logical_images[1]['length'], audit_windows,
                              fwsec['descriptors'] if fwsec is not None else None)
               if pins['general'] else None)
    updates, labels = {}, {}
    for site, name in sorted(sites.items()):
        old = u32(view, site)
        moved_to = relocate_address(old, regions, dest_low, dest_tail)
        if old and moved_to != old:
            updates[site], labels[site] = moved_to, name
    probes = pins['probes'] or (None, None)
    checksum_ranges = [(image['start'], image['start'] + image['length'])
                       for image in logical_images[:-1]] + [(last_logical, new_end)]
    if fwsec is None:
        checksum_ranges = [checksum_ranges[0], checksum_ranges[-1]]
    return dict(digest=hashlib.sha256(bank).hexdigest(), label=pins['label'], pins=pins,
                tgp_expected=probes[0], rel_expected=probes[1],
                images=images, view=view, bias=bias, legacy_length=legacy_length, bit_at=bit_at,
                tokens=tokens, sites=sites, regions=regions, scan=scan, general=general, tail_copy=tail,
                vfe_end=vfe_end, last_logical=last_logical, new_end=new_end,
                npds_length=logical_images[1]['length'], blocks=(new_end - last_logical) // 512,
                fwsec=fwsec, host_skip=0 if fwsec is not None else pins['legacy_start'],
                logical_images=logical_images, checksum_ranges=checksum_ranges,
                ds=last['ds'], npde=last['npde'],
                updates=updates, labels=labels)


def render(plan, bank):
    """Build the relocated legacy/NPDS chain (mobile: omit the IFR prefix too)."""
    view, pins = plan['view'], plan['pins']
    low, vfe, tail = plan['regions']['r_low'], plan['regions']['vfe'], plan['tail_copy']
    dest_low, dest_tail = pins['dest_low'], pins['dest_tail']
    new = bytearray(view)
    fwsec = plan['fwsec']
    if fwsec is not None:
        start, end = fwsec['slot']
        new[start:end] = b'\xff' * (end - start)
    new[dest_low:dest_low + low[1] - low[0]] = view[low[0]:low[1]]
    new[dest_tail:dest_tail + tail[1] - tail[0]] = view[tail[0]:tail[1]]
    new[low[0]:plan['vfe_end']] = view[vfe[0]:vfe[1]]
    del new[plan['new_end']:]
    new[plan['vfe_end']:plan['new_end']] = b'\xff' * (plan['new_end'] - plan['vfe_end'])
    for site, value in plan['updates'].items():
        struct.pack_into('<I', new, site, value)
    if fwsec is not None:
        if u32(new, plan['tokens']['p']['data']) != fwsec['table_out'][0]:
            raise RelocationError('relocated BIT[p] does not address the Falcon table')
        for original, relocated in ((fwsec['entry'], fwsec['entry_out']),
                                    (fwsec['production_entry'], fwsec['production_entry_out'])):
            a, b = original
            c, d = relocated
            if new[c:d] != view[a:b]:
                raise RelocationError('post-move Falcon entry verification failed')
        start, end = fwsec['entry_out']
        new[start:end] = b'\0' * (end - start)
    # Final NPDS image lengths: PCI data structure and PCI data extension.
    struct.pack_into('<H', new, plan['ds'] + 0x10, plan['blocks'])
    struct.pack_into('<H', new, plan['npde'] + 0x08, plan['blocks'])
    for start, end in plan['checksum_ranges']:
        new[end - 1] = 0
        new[end - 1] = (-sum(new[start:end])) & 0xFF
    return bank[:plan['host_skip']] + bytes(new)


def verify_payload(bank, payload, pins=None):
    """Check a payload against a freshly derived plan, accounting for every byte."""
    plan = plan_for(bank, pins)
    pins, legacy_start = plan['pins'], plan['host_skip']
    fwsec = plan['fwsec']
    view, legacy_length = plan['view'], plan['legacy_length']
    low, vfe, tail = plan['regions']['r_low'], plan['regions']['vfe'], plan['tail_copy']
    vfe_end, new_end = plan['vfe_end'], plan['new_end']
    if len(payload) != legacy_start + new_end:
        raise RelocationError('payload size differs from the plan')
    if payload[:legacy_start] != bank[:legacy_start]:
        raise RelocationError('IFR prefix differs from the source bank')
    new = payload[legacy_start:]
    fixed = {}
    for site, value in plan['updates'].items():
        for k, byte in enumerate(struct.pack('<I', value)):
            fixed[site + k] = byte
    for field in (plan['ds'] + 0x10, plan['npde'] + 0x08):
        fixed[field], fixed[field + 1] = plan['blocks'] & 0xFF, plan['blocks'] >> 8
    if fwsec is not None:
        fixed.update((site, 0) for site in range(*fwsec['entry_out']))
    checksum_bytes = {end - 1 for _, end in plan['checksum_ranges']}  # validated by the image sums below
    low_dest = (pins['dest_low'], pins['dest_low'] + low[1] - low[0])
    tail_dest = (pins['dest_tail'], pins['dest_tail'] + tail[1] - tail[0])
    bad = []
    for i, value in enumerate(new):
        if i in fixed:
            expected = fixed[i]
        elif i in checksum_bytes:
            continue
        elif low_dest[0] <= i < low_dest[1]:
            expected = view[low[0] + i - low_dest[0]]
        elif tail_dest[0] <= i < tail_dest[1]:
            expected = view[tail[0] + i - tail_dest[0]]
        elif fwsec is not None and fwsec['slot'][0] <= i < fwsec['slot'][1]:
            expected = 0xFF
        elif low[0] <= i < vfe_end:
            expected = view[vfe[0] + i - low[0]]
        elif i >= vfe_end:
            expected = 0xFF                                 # final NPDS padding
        else:
            expected = view[i]                              # unchanged, including zero gaps
        if value != expected:
            bad.append(i)
    if bad:
        raise RelocationError(f'{len(bad)} bytes differ from the plan, first at logical '
                              f'{[hex(i) for i in bad[:8]]}')

    images = walk_chain(payload, legacy_start)
    expected_chain = [(image['type'], image['length']) for image in plan['logical_images'][:-1]]
    expected_chain.append((0xE0, new_end - plan['last_logical']))
    if [(i['type'], i['length']) for i in images] != expected_chain:
        raise RelocationError('relocated chain shape is wrong')
    view2, bias, _ = logical_view(payload, images)
    if bias != 0 or view2 != new:
        raise RelocationError('relocated logical view or bias is wrong')
    sums = [sum(payload[i['start']:i['start'] + i['length']]) & 0xFF for i in images]
    if any(sums):
        raise RelocationError(f'image checksums are not zero: {sums}')
    if host_parser(payload, pins['pci_id']) != legacy_start:
        raise RelocationError('host loader parser rejects the payload')
    if new.count(b'\xff\xb8BIT\x00') != 1:
        raise RelocationError('BIT signature is not unique')
    image_starts = tuple(image['start'] for image in plan['logical_images'][1:])
    fake, tolerated = unexpected_signatures(view, new, image_starts, pins['general'])
    if fake:
        raise RelocationError(f'unexpected image signatures at {fake}')
    # Check every pointer's address and every moved region's bytes. On mobile,
    # unchanged data is already covered by byte accounting and semantic probes;
    # a fixed 256-byte read can extend into another table or modified metadata.
    # Preserve the original reviewed desktop verification.
    moved_lo, moved_hi = low[0], plan['regions']['r_tail'][1]
    ends = sorted({x for pair in plan['regions'].values() for x in pair})
    checked = 0
    for site in plan['sites']:
        old = u32(view, site)
        if not old:
            continue
        target = u32(new, site)
        if target != plan['updates'].get(site, old):
            raise RelocationError(f'pointer at {site:#x} does not have the expected address')
        if fwsec is not None and not moved_lo <= old < moved_hi:
            checked += 1
            continue
        span = (next(e for e in ends if e > old) - old) if moved_lo <= old < moved_hi else 0x100
        expected = view[old:old + span]
        if fwsec is not None:
            # A moved table span may include the intentionally cleared debug entry.
            a, b = fwsec['entry']
            start, end = max(old, a), min(old + len(expected), b)
            if start < end:
                expected = expected[:start - old] + bytes(end - start) + expected[end - old:]
        if new[target:target + span] != expected:
            raise RelocationError(f'pointer at {site:#x} does not resolve to the expected bytes')
        checked += 1
    if fwsec is not None:
        if len(payload) > RECEIVER_LIMIT:
            raise RelocationError('mobile payload exceeds the registry receiver limit')
        if u32(new, plan['tokens']['p']['data']) != fwsec['table_out'][0]:
            raise RelocationError('relocated BIT[p] does not address the Falcon table')
        a, b = fwsec['production_entry']
        c, d = fwsec['production_entry_out']
        start, end = fwsec['production']
        if new[c:d] != view[a:b] or new[start:end] != view[start:end]:
            raise RelocationError('FWSEC_PROD changed during relocation')
    tgp = rel = None
    if pins['probes'] is not None:
        p = plan['tokens']['P']['data']
        tgp = u32(new, u32(new, p + 0x2C) + 0xF4)
        rel = struct.unpack_from('<f', new, u32(new, p + 0x20) + 0x51F + 7)[0]
        if tgp != plan['tgp_expected'] or rel != plan['rel_expected']:
            raise RelocationError(f'edited values not preserved: TGP {tgp} REL {rel}')
    return dict(chain=[dict(type=i['type'], start=i['start'], length=i['length'], last=i['last'])
                       for i in images],
                byte_accounting='every output byte matched the re-derived plan',
                checksums_zero=True, host_parser_skip=legacy_start, bit_unique=True,
                pointer_fields_checked=checked, pointer_fields_updated=len(plan['updates']),
                tgp_max_mw=tgp, nvvdd_rel_max_uv=rel, gsp_bytes=new_end,
                preexisting_signatures_tolerated=tolerated, general=plan['general'],
                fwsec_dbg_reclaimed=fwsec is not None)
