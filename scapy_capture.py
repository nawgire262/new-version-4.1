import threading
import time
from pathlib import Path

try:
    from scapy.all import sniff, Dot11, Dot11Beacon, Dot11Elt, RadioTap
except ImportError:
    sniff = None
    Dot11 = None
    Dot11Beacon = None
    Dot11Elt = None
    RadioTap = None


def is_scapy_available():
    return sniff is not None and Dot11 is not None


def extract_beacon_frame_size(packet):
    """Return the raw IEEE 802.11 Beacon Frame Size (BFS) in bytes, or None."""
    if packet is None:
        return None
    if isinstance(packet, (bytes, bytearray)):
        return len(packet)
    if Dot11 is not None and hasattr(packet, "haslayer") and packet.haslayer(Dot11):
        dot11 = packet.getlayer(Dot11)
        if getattr(dot11, "type", None) == 0 and getattr(dot11, "subtype", None) == 8:
            try:
                return len(bytes(dot11))
            except Exception:
                return len(packet)
    return None


ENCRYPTION_OVERHEAD_BYTES = {
    "OPEN": 0,
    "NONE": 0,
    "WEP": 8,
    "TKIP": 20,
    "WPA": 20,
    "CCMP": 16,
    "AES": 16,
    "WPA2": 16,
    "WPA2-PSK": 16,
    "WPA3": 16,
    "WPA3-SAE": 16,
}


def normalize_frame_length(raw_len, encryption="OPEN", is_encrypted=False):
    """Subtract 802.11 cipher/IV/ICV/MIC overhead (WEP=8B, TKIP=20B, CCMP=16B, Open=0B)."""
    if raw_len is None:
        return None
    val = float(raw_len)
    if not is_encrypted and str(encryption or "OPEN").upper() in {"OPEN", "NONE"}:
        return round(max(0.0, val), 2)
    key = str(encryption or "OPEN").strip().upper()
    overhead = ENCRYPTION_OVERHEAD_BYTES.get(key)
    if overhead is None:
        overhead = 16 if ("CCMP" in key or "WPA2" in key or "WPA3" in key) else 20 if ("TKIP" in key or "WPA" in key) else 8 if "WEP" in key else 0
    return round(max(0.0, val - overhead), 2)


def compute_sequence_delta(prev_seq, curr_seq):
    """Compute modulo-4096 IEEE 802.11 sequence-number gap (delta SC)."""
    if prev_seq is None or curr_seq is None:
        return 0
    return (int(curr_seq) - int(prev_seq)) & 0xFFF


def extract_beacon_metadata(packet):
    """Extract BFS and structural Layer-2 beacon parameters from an 802.11 frame."""
    meta = {
        "bfs": extract_beacon_frame_size(packet),
        "beacon_interval": None,
        "supported_rates_count": 0,
        "cipher_suites_count": 0,
        "seq_num": None,
        "wpa3_sae_present": False,
        "wpa2_psk_present": False,
    }
    if packet is None or not hasattr(packet, "haslayer"):
        return meta
    if Dot11 is not None and packet.haslayer(Dot11):
        dot11 = packet.getlayer(Dot11)
        sc_raw = getattr(dot11, "SC", None)
        if sc_raw is not None:
            meta["seq_num"] = (int(sc_raw) >> 4) & 0xFFF
    if Dot11Beacon is not None and packet.haslayer(Dot11Beacon):
        beacon = packet.getlayer(Dot11Beacon)
        meta["beacon_interval"] = getattr(beacon, "beacon_interval", None)
    if Dot11Elt is not None and packet.haslayer(Dot11Elt):
        elt = packet.getlayer(Dot11Elt)
        while elt is not None and isinstance(elt, Dot11Elt):
            eid = getattr(elt, "ID", None)
            info = getattr(elt, "info", b"") or b""
            if eid in (1, 50):  # Supported Rates / Extended Supported Rates
                meta["supported_rates_count"] += len(info)
            elif eid == 48:  # RSN (WPA2/WPA3) IE
                meta["cipher_suites_count"] += 1
                if b"\x00\x0f\xac\x08" in info:
                    meta["wpa3_sae_present"] = True
                if b"\x00\x0f\xac\x02" in info:
                    meta["wpa2_psk_present"] = True
            elif eid == 221 and info.startswith(b"\x00P\xf2\x01"):  # Microsoft WPA IE
                meta["cipher_suites_count"] += 1
            elt = elt.payload if hasattr(elt, "payload") else None
    return meta


def _process_packet(packet):
    if not packet.haslayer(Dot11):
        return None

    dot11 = packet.getlayer(Dot11)
    frame_type = dot11.type
    subtype = dot11.subtype
    rssi = None
    if packet.haslayer(RadioTap) and hasattr(packet.getlayer(RadioTap), 'dBm_AntSignal'):
        rssi = packet.dBm_AntSignal

    seq_raw = getattr(dot11, "SC", None)
    seq_num = ((int(sc_raw) >> 4) & 0xFFF) if sc_raw is not None else None
    fc_field = int(getattr(dot11, "FCfield", 0) or 0)
    is_protected = bool(fc_field & 0x40)
    beacon_meta = extract_beacon_metadata(packet) if (frame_type == 0 and subtype == 8) else {}
    raw_len = len(bytes(dot11)) if hasattr(dot11, "__bytes__") else len(packet)
    enc_label = "WPA3" if beacon_meta.get("wpa3_sae_present") else ("WPA2" if (beacon_meta.get("wpa2_psk_present") or is_protected) else "OPEN")
    record = {
        'SSID': dot11.info.decode(errors='ignore') if hasattr(dot11, 'info') else None,
        'BSSID': dot11.addr3,
        'Source': dot11.addr2,
        'Destination': dot11.addr1,
        'FrameType': frame_type,
        'Subtype': subtype,
        'RSSI': rssi,
        'SeqNum': seq_num,
        'Deauth': int(frame_type == 0 and subtype == 12),
        'BFS': beacon_meta.get('bfs'),
        'NormalizedFrameLen': normalize_frame_length(raw_len, encryption=enc_label, is_encrypted=is_protected),
        'BeaconInterval': beacon_meta.get('beacon_interval'),
        'SupportedRates': beacon_meta.get('supported_rates_count', 0),
        'CipherSuites': beacon_meta.get('cipher_suites_count', 0),
    }
    return record


def _sniff_worker(interface, packet_count, timeout, output_path):
    if sniff is None:
        raise RuntimeError("Scapy is not installed")

    packets = sniff(iface=interface, count=packet_count, timeout=timeout, monitor=True)
    records = []
    for packet in packets:
        record = _process_packet(packet)
        if record:
            records.append(record)

    if records and output_path:
        Path(output_path).write_text(str(records), encoding='utf-8')
    return records


def run_scapy_sniffer(interface='wlan0', packet_count=100, timeout=20, output_path='scapy_capture.log'):
    thread = threading.Thread(
        target=_sniff_worker,
        args=(interface, packet_count, timeout, output_path),
        daemon=True,
    )
    thread.start()
    return thread
