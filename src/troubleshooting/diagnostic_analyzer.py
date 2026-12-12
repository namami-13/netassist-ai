"""Passive analyzer for user-supplied network diagnostic outputs (no active scanning)."""

from __future__ import annotations

import ipaddress
import re
from dataclasses import dataclass, field


@dataclass
class DiagnosticFinding:
    """Single contextual observation inferred from user-provided diagnostics."""

    field_name: str
    severity: str  # "info", "warning", "critical"
    signal: str
    observation: str
    next_action: str
    category_hint: str | None = None


@dataclass
class DiagnosticAnalysis:
    """Aggregated findings from all manually supplied diagnostic inputs."""

    findings: list[DiagnosticFinding] = field(default_factory=list)
    category_hints: list[str] = field(default_factory=list)
    summary_text: str = ""

    def has_inputs(self) -> bool:
        """Return True when at least one diagnostic finding was generated."""
        return len(self.findings) > 0


def _parse_ip(raw_value: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    """Parse an IP address string (optionally with CIDR suffix) safely."""
    cleaned = raw_value.strip().split("/")[0].strip()
    if not cleaned:
        return None
    try:
        return ipaddress.ip_address(cleaned)
    except ValueError:
        return None


def analyze_diagnostics(
    ip_address: str = "",
    default_gateway: str = "",
    dns_server: str = "",
    ping_result: str = "",
    traceroute_result: str = "",
    nslookup_result: str = "",
    vpn_status: str = "Not Used",
) -> DiagnosticAnalysis:
    """Analyze user-provided diagnostic details without executing network scans."""
    findings: list[DiagnosticFinding] = []

    ip_clean = ip_address.strip()
    gw_clean = default_gateway.strip()
    dns_clean = dns_server.strip()
    ping_clean = ping_result.strip().lower()
    trace_clean = traceroute_result.strip().lower()
    ns_clean = nslookup_result.strip().lower()
    vpn_clean = vpn_status.strip()

    # 1. IP Address check
    if ip_clean:
        parsed_ip = _parse_ip(ip_clean)
        if parsed_ip is None:
            findings.append(
                DiagnosticFinding(
                    field_name="IP Address",
                    severity="warning",
                    signal="Unrecognized IP format",
                    observation=f"'{ip_clean}' does not appear to be a valid IPv4/IPv6 address.",
                    next_action="Run `ipconfig /all` (Windows) or `ip addr` (Linux/macOS) to verify the adapter IP.",
                    category_hint="Connectivity Issue",
                )
            )
        elif isinstance(parsed_ip, ipaddress.IPv4Address):
            if parsed_ip in ipaddress.IPv4Network("169.254.0.0/16"):
                findings.append(
                    DiagnosticFinding(
                        field_name="IP Address",
                        severity="critical",
                        signal="APIPA self-assigned IP (169.254.x.x)",
                        observation="The host fell back to APIPA because no DHCP server responded.",
                        next_action="Verify physical/Wi-Fi link, DHCP scope availability, and switch VLAN/relay configuration.",
                        category_hint="DHCP Issue",
                    )
                )
            elif parsed_ip.is_loopback:
                findings.append(
                    DiagnosticFinding(
                        field_name="IP Address",
                        severity="warning",
                        signal="Loopback address entered",
                        observation="127.0.0.1 tests the local TCP/IP stack only, not external LAN connectivity.",
                        next_action="Check the assigned LAN/Wi-Fi IP address on the active adapter.",
                    )
                )
            elif parsed_ip.is_private:
                findings.append(
                    DiagnosticFinding(
                        field_name="IP Address",
                        severity="info",
                        signal="Valid private RFC 1918 IP",
                        observation=f"Host has private IP `{parsed_ip}`, requiring NAT at the edge router for internet access.",
                        next_action="Confirm default gateway and NAT rules if external sites fail.",
                    )
                )

    # 2. Default Gateway check
    if gw_clean:
        parsed_gw = _parse_ip(gw_clean)
        if parsed_gw is None and gw_clean.lower() in {"none", "blank", "empty", "n/a", "missing"}:
            findings.append(
                DiagnosticFinding(
                    field_name="Default Gateway",
                    severity="critical",
                    signal="Missing default gateway",
                    observation="Without a default gateway, traffic cannot leave the local subnet.",
                    next_action="Check DHCP Option 3 or static IPv4 gateway configuration.",
                    category_hint="DHCP Issue",
                )
            )
        elif parsed_gw is not None and ip_clean and gw_clean == ip_clean:
            findings.append(
                DiagnosticFinding(
                    field_name="Default Gateway",
                    severity="critical",
                    signal="Gateway equals host IP",
                    observation="Default gateway matches the host's own IP address, breaking off-subnet routing.",
                    next_action="Set the default gateway to the router/SVI IP on this subnet.",
                    category_hint="Routing Issue",
                )
            )

    # 3. DNS Server check
    if dns_clean:
        if dns_clean.lower() in {"none", "blank", "empty", "n/a", "missing"}:
            findings.append(
                DiagnosticFinding(
                    field_name="DNS Server",
                    severity="critical",
                    signal="No DNS server configured",
                    observation="Hostnames cannot resolve without a configured DNS resolver.",
                    next_action="Configure DHCP DNS options or test a known resolver such as 8.8.8.8 / internal DNS.",
                    category_hint="DNS Issue",
                )
            )
        elif dns_clean in {"127.0.0.1", "::1"}:
            findings.append(
                DiagnosticFinding(
                    field_name="DNS Server",
                    severity="info",
                    signal="Local stub DNS resolver",
                    observation="DNS points to localhost stub resolver (`127.0.0.1`), common on systemd-resolved or local DNS proxies.",
                    next_action="Verify upstream forwarders if `nslookup` returns SERVFAIL or timeouts.",
                    category_hint="DNS Issue",
                )
            )

    # 4. Ping Result check
    if ping_clean:
        if any(tok in ping_clean for tok in ["gateway ok", "ping gateway works", "gateway reachable", "ip works"]):
            findings.append(
                DiagnosticFinding(
                    field_name="Ping Result",
                    severity="warning",
                    signal="Gateway reachable, external target failing",
                    observation="Local Layer 2/Layer 3 path to the gateway works; failure occurs at DNS, NAT, routing, or firewall.",
                    next_action="Test `ping 8.8.8.8` (raw IP) and `nslookup example.com` to separate DNS from routing.",
                    category_hint="Routing Issue",
                )
            )
        if any(tok in ping_clean for tok in ["100% loss", "timed out", "unreachable", "general failure", "transmit failed"]):
            findings.append(
                DiagnosticFinding(
                    field_name="Ping Result",
                    severity="critical",
                    signal="ICMP packet failure / timeout",
                    observation="Ping indicates packet loss, unreachable destination, or blocked ICMP.",
                    next_action="Check physical link, ARP/gateway reachability, or host firewall ICMP policies.",
                    category_hint="Connectivity Issue",
                )
            )
        if any(tok in ping_clean for tok in ["packet loss", "high latency", "ms", "spike", "jitter"]):
            ms_matches = [int(m) for m in re.findall(r"(\d+)\s*ms", ping_clean)]
            loss_matches = [int(m) for m in re.findall(r"(\d+)\s*%\s*(?:packet\s*)?loss", ping_clean)]
            high_rtt = any(val >= 120 for val in ms_matches)
            nonzero_loss = any(val > 0 for val in loss_matches)
            if high_rtt or nonzero_loss or "packet loss" in ping_clean or "high latency" in ping_clean:
                findings.append(
                    DiagnosticFinding(
                        field_name="Ping Result",
                        severity="warning",
                        signal="Elevated latency or partial packet loss",
                        observation="Observed latency spikes or partial drops suggest congestion, Wi-Fi interference, or upstream degradation.",
                        next_action="Compare wired vs. Wi-Fi ping to the gateway and external hops.",
                        category_hint="Performance Issue",
                    )
                )

    # 5. Traceroute check
    if trace_clean:
        if any(tok in trace_clean for tok in ["hop 1", "stops after", "first hop", "fails at hop 2"]):
            findings.append(
                DiagnosticFinding(
                    field_name="Traceroute Result",
                    severity="warning",
                    signal="Path stops after first hop",
                    observation="Traffic reaches the local gateway (Hop 1) but does not progress upstream.",
                    next_action="Check WAN interface, default route (`0.0.0.0/0`), NAT, and edge firewall rules.",
                    category_hint="Routing Issue",
                )
            )
        elif any(tok in trace_clean for tok in ["ttl expired", "loop", "* * *", "timeout"]):
            findings.append(
                DiagnosticFinding(
                    field_name="Traceroute Result",
                    severity="warning",
                    signal="Traceroute timeouts or routing loop",
                    observation="Intermediate hops are either filtering ICMP TTL-exceeded messages or looping packets.",
                    next_action="Inspect repeating hop IPs for routing loops or verify where packets stop.",
                    category_hint="Routing Issue",
                )
            )

    # 6. nslookup check
    if ns_clean:
        if any(tok in ns_clean for tok in ["timed out", "nxdomain", "servfail", "can't find", "non-existent", "fail", "refused"]):
            findings.append(
                DiagnosticFinding(
                    field_name="nslookup Result",
                    severity="critical",
                    signal="DNS lookup error reported",
                    observation="Name resolution failed (`timed out`, `NXDOMAIN`, or `SERVFAIL`).",
                    next_action="Retry `nslookup <domain> 8.8.8.8` to check whether the issue is your configured DNS server.",
                    category_hint="DNS Issue",
                )
            )
        elif any(tok in ns_clean for tok in ["address:", "resolved", "ok", "works"]):
            findings.append(
                DiagnosticFinding(
                    field_name="nslookup Result",
                    severity="info",
                    signal="DNS lookup succeeded",
                    observation="`nslookup` returned an address, suggesting DNS resolution is functional for that query.",
                    next_action="If the app still fails, check TCP port firewall rules or proxy/TLS settings.",
                    category_hint="Firewall Issue",
                )
            )

    # 7. VPN status check
    if vpn_clean and vpn_clean not in {"Not Used", "None"}:
        if "Failed" in vpn_clean or "Stuck" in vpn_clean or "Disconnected" in vpn_clean:
            findings.append(
                DiagnosticFinding(
                    field_name="VPN Status",
                    severity="critical",
                    signal=f"VPN state: {vpn_clean}",
                    observation="The VPN tunnel is failing to establish or stay connected.",
                    next_action="Check base internet access, UDP 500/4500 or TCP 443 firewall allowance, and MFA/certificates.",
                    category_hint="VPN Issue",
                )
            )
        elif "No Internal" in vpn_clean or "Connected" in vpn_clean:
            findings.append(
                DiagnosticFinding(
                    field_name="VPN Status",
                    severity="warning" if "No Internal" in vpn_clean else "info",
                    signal=f"VPN state: {vpn_clean}",
                    observation="An active VPN tunnel alters routing tables, DNS resolvers, and interface MTU.",
                    next_action="Inspect `route print` and VPN split-tunnel/DNS push settings while connected.",
                    category_hint="VPN Issue",
                )
            )

    hints = list(dict.fromkeys(f.category_hint for f in findings if f.category_hint))
    summary = " ".join(f"{f.signal}. {f.observation}" for f in findings)
    return DiagnosticAnalysis(findings=findings, category_hints=hints, summary_text=summary)
