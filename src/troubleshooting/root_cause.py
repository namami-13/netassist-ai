"""Intelligent root cause hypothesis generator (never presents hypotheses as confirmed diagnoses)."""

from __future__ import annotations

from dataclasses import dataclass

from src.troubleshooting.diagnostic_analyzer import DiagnosticAnalysis

_CATEGORY_ROOT_CAUSES: dict[str, list[tuple[str, str]]] = {
    "DNS Issue": [
        (
            "Unreachable or unresponsive DNS server",
            "The primary DNS forwarder may be offline, blocked on UDP/TCP port 53, or unreachable across the WAN.",
        ),
        (
            "Incorrect or stale DNS configuration",
            "The client may point to a public resolver for internal hostnames or hold stale cached A/AAAA records.",
        ),
        (
            "DNS forwarder or zone resolution error (NXDOMAIN / SERVFAIL)",
            "Authoritative records may be missing, expired, or misconfigured on the upstream DNS zone.",
        ),
    ],
    "DHCP Issue": [
        (
            "DHCP server unreachable or missing DHCP relay",
            "DHCP Discover broadcasts cannot cross routers without an `ip helper-address` relay configuration.",
        ),
        (
            "DHCP scope exhaustion",
            "All available IP leases in the subnet pool may be allocated, forcing new clients to fall back to APIPA (`169.254.x.x`).",
        ),
        (
            "Rogue DHCP server or IP address conflict",
            "An unauthorized router or overlapping static IP reservation could be issuing invalid leases or conflicting gateways.",
        ),
    ],
    "Routing Issue": [
        (
            "Missing default or upstream static/dynamic route",
            "The gateway router may lack a `0.0.0.0/0` default route or a route to the remote destination/return subnet.",
        ),
        (
            "Edge NAT/PAT translation failure",
            "Private internal RFC 1918 addresses may not be translated properly at the internet edge firewall or router.",
        ),
        (
            "Asymmetric routing or subnet mask mismatch",
            "An incorrect subnet mask on the host or split forward/return paths across stateful firewalls can drop packets.",
        ),
    ],
    "Connectivity Issue": [
        (
            "Physical link, cabling, or adapter failure (Layer 1)",
            "A disconnected/damaged Ethernet cable, disabled NIC, or bad SFP transceiver breaks local link continuity.",
        ),
        (
            "Switch port protection or Layer 2 loop (Layer 2)",
            "Port Security, STP BPDU Guard (`err-disabled`), or duplex mismatches can isolate an access port.",
        ),
        (
            "Wi-Fi association or 802.1X authentication failure",
            "Failed wireless authentication or weak association prevents the client from reaching the local gateway.",
        ),
    ],
    "Firewall Issue": [
        (
            "Port or protocol blocked by host or perimeter ACL",
            "ICMP ping may be allowed while required application TCP/UDP ports are dropped by Windows Firewall, iptables, or an edge ACL.",
        ),
        (
            "Restrictive network profile or implicit deny rule",
            "A host interface categorized as `Public` or hitting a firewall's default deny rule drops inbound/outbound sessions.",
        ),
        (
            "SSL/TLS inspection or NGFW application filtering",
            "Deep packet inspection or URL filtering may reject certificates or block specific API endpoints.",
        ),
    ],
    "VPN Issue": [
        (
            "Blocked VPN tunnel ports or failed handshake",
            "Local Wi-Fi/ISP policies may block UDP 500/4500 or UDP 1194, or client MFA/certificates may be invalid.",
        ),
        (
            "Missing split-tunnel routes or VPN DNS mismatch",
            "Once connected, traffic for corporate subnets or internal DNS zones may still route outside the virtual adapter.",
        ),
        (
            "Path MTU fragmentation inside encrypted tunnel",
            "Encapsulation overhead without MSS clamping can cause large HTTPS/SSH packets to stall silently.",
        ),
    ],
    "VLAN Issue": [
        (
            "Missing or inactive inter-VLAN Layer 3 routing (SVI)",
            "Traffic between different VLANs requires an active Layer 3 gateway/SVI with `ip routing` enabled.",
        ),
        (
            "Trunk allowed-VLAN pruning or native VLAN mismatch",
            "802.1Q uplinks between switches may omit the target VLAN ID or disagree on the untagged native VLAN.",
        ),
        (
            "Incorrect switch access port VLAN assignment",
            "The endpoint port may be placed in the wrong VLAN or blocked by an inter-VLAN ACL.",
        ),
    ],
    "Performance Issue": [
        (
            "Link bandwidth saturation and bufferbloat",
            "Heavy downloads, backups, or missing QoS policies can fill router queues and spike latency.",
        ),
        (
            "Wi-Fi RF interference or weak signal quality",
            "Congested 2.4 GHz channels or low RSSI trigger constant frame retries and high jitter.",
        ),
        (
            "Upstream ISP congestion or faulty physical link errors",
            "CRC errors on local ports or congested transit hops beyond Hop 1 cause recurring packet loss.",
        ),
    ],
}


@dataclass
class RootCauseHypothesis:
    """Possible (not confirmed) root cause ranked by relevance."""

    title: str
    rationale: str
    confidence_note: str


def generate_root_causes(
    predicted_category: str,
    problem_text: str,
    diagnostics: DiagnosticAnalysis | None = None,
) -> list[RootCauseHypothesis]:
    """
    Generate ranked possible root causes from ML category + diagnostic signals.

    All items are intentionally phrased as hypotheses requiring verification.
    """
    hypotheses: list[RootCauseHypothesis] = []
    seen_titles: set[str] = set()

    # 1. Contextual hypotheses triggered directly by supplied diagnostic signals
    if diagnostics and diagnostics.has_inputs():
        for finding in diagnostics.findings:
            if finding.severity in {"critical", "warning"}:
                title = f"Possible {finding.signal}"
                if title not in seen_titles:
                    seen_titles.add(title)
                    hypotheses.append(
                        RootCauseHypothesis(
                            title=title,
                            rationale=f"Observed from {finding.field_name}: {finding.observation}",
                            confidence_note="Diagnostic signal — verify with recommended check",
                        )
                    )

    # 2. Special contextual case: gateway reachable, internet failing
    text_lower = problem_text.lower()
    if "gateway" in text_lower and any(
        tok in text_lower for tok in ["internet", "google", "website", "external"]
    ):
        for title, rationale in [
            (
                "Possible DNS resolution failure",
                "Local gateway responds, so Layer 2/3 up to the router works, but domain lookups may be failing.",
            ),
            (
                "Possible upstream WAN / routing or NAT outage",
                "The gateway can be pinged, yet packets beyond Hop 1 may be dropped due to missing routes, broken NAT, or ISP outage.",
            ),
            (
                "Possible outbound firewall or proxy restriction",
                "An edge firewall rule or proxy policy may allow local gateway ICMP while blocking external HTTP/HTTPS traffic.",
            ),
        ]:
            if title not in seen_titles:
                seen_titles.add(title)
                hypotheses.append(
                    RootCauseHypothesis(
                        title=title,
                        rationale=rationale,
                        confidence_note="Symptom correlation — requires verification",
                    )
                )

    # 3. Category-level root cause candidates
    for title, rationale in _CATEGORY_ROOT_CAUSES.get(predicted_category, []):
        prefixed = f"Possible {title[0].lower()}{title[1:]}"
        if prefixed not in seen_titles:
            seen_titles.add(prefixed)
            hypotheses.append(
                RootCauseHypothesis(
                    title=prefixed,
                    rationale=rationale,
                    confidence_note=f"Consistent with {predicted_category} pattern (unconfirmed)",
                )
            )

    return hypotheses[:5]
