"""Truth-side communication channel for teams (REALITY §1 "thin comms"; BRIEF "Comms and coordination").

One shared half-duplex broadcast channel per team (acoustic underwater, radio in air). Per decision epoch the robots
that want to talk are served in priority order until the epoch's airtime is used up (one transmitter at a time, as
acoustic modems and the RFD900x TDM firmware do); a message that does not fit is truncated (fewer track entries) or
not sent. Each receiver hears each packet with a range-dependent loss probability; the message header (sender pose,
intent) is one unit and every track entry is another, lost independently. Delivery time = start of the sender's turn
in the epoch + airtime + propagation (range / c) + modem processing latency. Images are never sent.

Every number below is a row for docs/SOURCES.md (comms.*); the lead copies them. Sources:
  WL_M64     Water Linked Modem-M64 (sold for BlueROV2 by Blue Robotics): "two-way half-duplex 64bps acoustic
             modem", 200 m max range, 8-byte packet payload (~1 packet/s), 10-18 V at 216 mA/12 V = 2.6 W
             (docs.waterlinked.com/modem-m64; datasheet W-MK-19009-1, 2019-02-19). Typical latency ~0.5 s
             (iSensys reseller listing; Oceanxer lists 1.5-2.5 s: SWEPT).
  S2CR_18_34 EvoLogics S2C R 18/34 (now "PRO 18/34"): up to 13.9 kbit/s, range 2000 m (EvoLogics corrected listing
             2025; the old datasheet's 3500 m is "near-ideal"), 2.8 W transmit at 1000 m (S2CR 18/34 datasheet,
             esonetyellowpages.com). Packet size 64 B ("instant message" class) ASSUMED.
  RFD900X    RFDesign RFD900x 900 MHz telemetry radio (ArduPilot/RoboBoat practice): 64 kbit/s default air rate,
             line-of-sight range 40 km or more depending on antennas, 1 W RF (RFD900x DataSheet V1.2). Electrical
             draw ~4 W transmitting ASSUMED. Packet 252 B (firmware max frame) ASSUMED.
  Loss vs range: no datasheet gives a packet-error curve. PER(d) = per0 + (1 - per0) * sigmoid((d - f50 r_max) /
             (fw r_max)), 1 beyond r_max. per0 (multipath floor in harbours) and f50, fw are ASSUMED and SWEPT
             (acoustic per0 0.1 in {0, 0.1, 0.25, 0.4}; radio 0.02).
  Sound speed 1500 m/s (0.67 s/km, REALITY §1).
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp


class ChannelSpec(NamedTuple):
    name: str
    bitrate_bps: float      # payload bit rate
    r_max_m: float          # maximum range (datasheet)
    per0: float             # packet error floor at short range (ASSUMED, swept)
    f50: float              # range fraction of r_max where loss reaches half way to 1 (ASSUMED)
    fw: float               # width of the loss rise as a fraction of r_max (ASSUMED)
    c_m_s: float            # propagation speed
    proc_s: float           # modem processing / framing latency per message (s)
    packet_bits: int        # payload bits per packet (one loss draw per packet-sized unit)
    tx_w: float             # electrical power while transmitting (W)
    guard: float = 0.1      # fraction of each epoch lost to turn-around / guard times (ASSUMED)


WL_M64 = ChannelSpec("wl_m64", 64.0, 200.0, 0.10, 0.8, 0.05, 1500.0, 0.5, 64, 2.6)
S2CR_18_34 = ChannelSpec("evologics_s2cr_18_34", 13900.0, 2000.0, 0.10, 0.8, 0.05, 1500.0, 0.5, 512, 2.8)
RFD900X = ChannelSpec("rfd900x", 64000.0, 40000.0, 0.02, 0.8, 0.05, 3.0e8, 0.02, 2016, 4.0)
NONE = ChannelSpec("none", 1e-9, 0.0, 1.0, 0.8, 0.05, 1500.0, 0.0, 64, 0.0)   # comms dropout: nothing gets through

# upper-bound arm (not hardware): no loss, no range limit, no airtime limit, no latency; message format unchanged
PERFECT = ChannelSpec("perfect", 1e12, 1e12, 0.0, 0.8, 0.05, 3.0e8, 0.0, 2016, 0.0, guard=0.0)
CHANNELS = {c.name: c for c in (WL_M64, S2CR_18_34, RFD900X, NONE, PERFECT)}


def default_channel(domain):
    return RFD900X if domain == "asv" else WL_M64


def p_loss(spec: ChannelSpec, d):
    """Per-packet loss probability at range d (m)."""
    rm = max(spec.r_max_m, 1e-6)
    rise = jax.nn.sigmoid((d - spec.f50 * rm) / (spec.fw * rm))
    p = spec.per0 + (1.0 - spec.per0) * rise
    return jnp.where(d > spec.r_max_m, 1.0, p)


def airtime(spec: ChannelSpec, bits):
    return bits / spec.bitrate_bps


def arbitrate(spec: ChannelSpec, want, hdr_bits, unit_bits, n_units, prio, epoch_s):
    """Serve senders in descending priority on one half-duplex channel within one epoch.
    want [NR] bool; hdr_bits [NR] (header incl. intent and optional digest); unit_bits scalar (one track entry);
    n_units [NR] track entries each sender would like to send; prio [NR] float.
    Returns sent [NR] bool, n_sent [NR] int (entries that fit), bits [NR], t_start [NR] (s from epoch start)."""
    cap = spec.bitrate_bps * epoch_s * (1.0 - spec.guard)
    order = jnp.argsort(-jnp.where(want, prio, -jnp.inf))
    rank = jnp.argsort(order)

    def body(used, i):
        room = cap - used
        w = want[i]
        fits = w & (hdr_bits[i] <= room)
        n = jnp.where(fits, jnp.clip(jnp.floor((room - hdr_bits[i]) / unit_bits), 0, n_units[i]), 0).astype(jnp.int32)
        b = jnp.where(fits, hdr_bits[i] + n * unit_bits, 0.0)
        return used + b, (fits, n, b, used)

    _, (fits, n, b, start) = jax.lax.scan(body, jnp.zeros(()), order)
    # back to robot order
    return fits[rank], n[rank], b[rank], start[rank] / spec.bitrate_bps


def deliver(spec: ChannelSpec, key, pos, sent, n_sent, bits, t_start, n_units_max, unit_bits, hdr_bits):
    """Per (sender i, receiver j): header delivered [NR, NR], entry k delivered [NR, NR, K], arrival delay (s) [NR, NR]
    after the epoch start. pos [NR, 3] TRUE positions (the channel is truth-side). Self-delivery is masked off."""
    NR = pos.shape[0]
    d = jnp.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
    pl = p_loss(spec, d)
    k1, k2 = jax.random.split(key)
    # header: lost if any of its packets is lost
    n_hp = jnp.maximum(jnp.ceil(hdr_bits / spec.packet_bits), 1.0)               # [NR]
    p_hdr = (1.0 - pl) ** n_hp[:, None]
    hdr_ok = (jax.random.uniform(k1, (NR, NR)) < p_hdr) & sent[:, None] & ~jnp.eye(NR, dtype=bool)
    n_tp = jnp.maximum(jnp.ceil(unit_bits / spec.packet_bits), 1.0)
    p_trk = (1.0 - pl) ** n_tp
    u = jax.random.uniform(k2, (NR, NR, n_units_max))
    kk = jnp.arange(n_units_max)
    trk_ok = (u < p_trk[..., None]) & hdr_ok[..., None] & (kk[None, None, :] < n_sent[:, None, None])
    delay = t_start[:, None] + airtime(spec, bits)[:, None] + d / spec.c_m_s + spec.proc_s
    return hdr_ok, trk_ok, delay
