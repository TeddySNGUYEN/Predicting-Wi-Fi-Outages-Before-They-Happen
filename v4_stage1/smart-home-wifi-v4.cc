// V4-Lightweight candidate for ns-3.45. Original V3 preserved separately.
// Explicit mechanism, bidirectional path attenuation, co-channel traffic,
// separate station-downlink/AP-uplink measurements, causal probe-bin labels.
// Compile and validate five pilots on ns-3.45 before using this code for evidence.
// ns-3.45 trace generator for the CA-HMM smart-home Wi-Fi study.
// Build from the ns-3.45 source root:   ./ns3 build scratch/smart-home-wifi
//
// Day-long baseline run (no injected failure):
//   ./ns3 run "smart-home-wifi --scenario=apartment --seed=1 --run=1 --simSeconds=86400 --neighbourBss=1"
// Randomized event run (event kind, time of day and ramp shape are drawn from
// the run's RNG stream):
//   ./ns3 run "smart-home-wifi --scenario=apartment --seed=1 --run=301 --simSeconds=1800 --neighbourBss=1 --injectPowerRamp=1 --randomizeEvent=1 --outCsv=runs/processed_v2/events/apartment_event_run301.csv"
//
// Revision notes (v3):
//  * Randomized ramp events no longer end in a forced AP-off phase by default
//    (--forcedOutageProbability=0). An outage occurs only if the power reduction
//    (15-50 dB) actually breaks the link, so its timing follows the degradation.
//  * With probability --abruptProbability a randomized run is instead an abrupt
//    AP-off event with no precursor (event_type=ap_off), reported separately.
//  * --contextRateRatio makes ramps more likely to start in the busy windows
//    (evening, neighbouring-BSS activity), as Section V-B describes; abrupt
//    events stay uniform in time.
//  * Event-free behaviour is unchanged from v2, so v2 baseline runs remain valid.
//
// Revision notes (v2):
//  * RSSI and SNR are measured at each station from frames decoded from the AP
//    (WifiPhy MonitorSnifferRx). The former deterministic proxies, which were
//    computed from the injected ramp fraction and leaked the injection
//    schedule, are removed. snr_db is signal minus noise-plus-interference as
//    reported by the PHY, i.e. an SINR.
//  * Retry ratio, uplink PHY rate and rate downshifts come from the station's
//    transmitted data MPDUs (MonitorSnifferTx); busy_ratio is the fraction of
//    each bin the station PHY spent in CCA_BUSY, RX or TX (PHY state trace);
//    association is taken from the StaWifiMac Assoc/DeAssoc traces.
//  * offered_load_mbps is the load actually configured in the traffic
//    generators, not a separate formula.
//  * --timeOffset sets the time of day at t=0, so event runs need not all start
//    at midnight. Context and traffic schedules follow the shifted clock.
//  * --randomizeEvent draws the ramp start, ramp/hold/recovery durations,
//    power loss, time offset and whether the ramp ends in a forced AP-off
//    phase. Ramps without a forced AP-off may or may not produce outages; the
//    label is decided only by probe delivery.
//  * --neighbourBss adds a co-channel neighbouring BSS that transmits during the
//    interference_context windows, so that flag now marks real contention.
//  * Injection metadata are written for auditing only and must not be used as
//    model inputs.

#include "ns3/applications-module.h"
#include "ns3/core-module.h"
#include "ns3/internet-module.h"
#include "ns3/mobility-module.h"
#include "ns3/network-module.h"
#include "ns3/propagation-module.h"
#include "ns3/wifi-module.h"

#include "ns3/ampdu-subframe-header.h"
#include "ns3/sta-wifi-mac.h"
#include "ns3/wifi-mac-header.h"
#include "ns3/wifi-phy-state-helper.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

using namespace ns3;

namespace
{
constexpr double kBinSeconds = 1.0;
constexpr uint32_t kProbeBytes = 128;
constexpr uint16_t kPort = 9000;
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

struct BinStats
{
    // Application-level UDP echo probes.
    uint32_t tx{0};
    uint32_t rx{0}; // reply received within the probe's send bin
    uint32_t lateRx{0}; // replies arriving after the send bin, audit only
    double probeSentTime{kNaN};
    uint32_t uplinkFrames{0};
    double uplinkRssiSumDbm{0.0};
    double uplinkSinrSumDb{0.0};
    double rttSumMs{0.0};
    double rttSqSumMs{0.0};
    // Downlink PHY: frames from the AP decoded by this station.
    uint32_t apFrames{0};
    double rssiSumDbm{0.0};
    double snrSumDb{0.0};
    // Uplink MAC/PHY: data MPDUs transmitted by this station to the AP.
    uint32_t txDataMpdus{0};
    uint32_t txRetryMpdus{0};
    double txRateSumMbps{0.0};
    uint32_t rateDownshifts{0};
    // Station PHY time spent in CCA_BUSY, RX or TX.
    double busySeconds{0.0};
    uint32_t deassocEvents{0};
};

struct LinkData
{
    uint32_t station{0};
    double distanceM{0.0};
    uint32_t runSeed{1};
    std::vector<BinStats> bins;
    std::vector<std::pair<double, bool>> assocChanges; // (time, associated)
    double lastTxRateMbps{-1.0};
};

std::vector<LinkData>* g_links = nullptr;
Mac48Address g_apMac;
std::vector<Mac48Address> g_staMacs;

int
BinIndex(double t)
{
    if (!g_links || g_links->empty() || t < 0)
    {
        return -1;
    }
    const auto bin = static_cast<int64_t>(std::floor(t / kBinSeconds));
    return bin < static_cast<int64_t>((*g_links)[0].bins.size()) ? static_cast<int>(bin) : -1;
}

class ProbeServerApp : public Application
{
  public:
    void Setup(uint16_t port)
    {
        m_port = port;
    }

  private:
    void StartApplication() override
    {
        m_socket = Socket::CreateSocket(GetNode(), UdpSocketFactory::GetTypeId());
        m_socket->Bind(InetSocketAddress(Ipv4Address::GetAny(), m_port));
        m_socket->SetRecvCallback(MakeCallback(&ProbeServerApp::Receive, this));
    }

    void StopApplication() override
    {
        if (m_socket)
        {
            m_socket->Close();
            m_socket = nullptr;
        }
    }

    void Receive(Ptr<Socket> socket)
    {
        Address from;
        while (auto packet = socket->RecvFrom(from))
        {
            socket->SendTo(packet, 0, from); // UDP echo response
        }
    }

    Ptr<Socket> m_socket;
    uint16_t m_port{0};
};

class ProbeClientApp : public Application
{
  public:
    void Setup(Ipv4Address server,
               uint16_t port,
               uint32_t station,
               double intervalSeconds,
               LinkData* link)
    {
        m_server = server;
        m_port = port;
        m_station = station;
        m_interval = intervalSeconds;
        m_link = link;
    }

  private:
    // PacketTag stores the probe sequence and send time for RTT measurement.
    class ProbeTag : public Tag
    {
      public:
        static TypeId GetTypeId()
        {
            static TypeId tid =
                TypeId("ns3::ProbeTag").SetParent<Tag>().AddConstructor<ProbeTag>();
            return tid;
        }

        TypeId GetInstanceTypeId() const override
        {
            return GetTypeId();
        }

        uint32_t GetSerializedSize() const override
        {
            return 12;
        }

        void Serialize(TagBuffer i) const override
        {
            i.WriteU32(m_seq);
            i.WriteU64(m_timeNs);
        }

        void Deserialize(TagBuffer i) override
        {
            m_seq = i.ReadU32();
            m_timeNs = i.ReadU64();
        }

        void Print(std::ostream& os) const override
        {
            os << m_seq << ":" << m_timeNs;
        }

        void Set(uint32_t seq, uint64_t timeNs)
        {
            m_seq = seq;
            m_timeNs = timeNs;
        }

        uint32_t GetSeq() const
        {
            return m_seq;
        }

      private:
        uint32_t m_seq{0};
        uint64_t m_timeNs{0};
    };

    void StartApplication() override
    {
        m_running = true;
        m_socket = Socket::CreateSocket(GetNode(), UdpSocketFactory::GetTypeId());
        m_socket->SetRecvCallback(MakeCallback(&ProbeClientApp::Receive, this));
        SendProbe();
    }

    void StopApplication() override
    {
        m_running = false;
        if (m_sendEvent.IsPending())
        {
            Simulator::Cancel(m_sendEvent);
        }
        if (m_socket)
        {
            m_socket->Close();
            m_socket = nullptr;
        }
    }

    void SendProbe()
    {
        if (!m_running || !m_link)
        {
            return;
        }
        const uint32_t seq = m_sequence++;
        const uint64_t nowNs = Simulator::Now().GetNanoSeconds();
        Ptr<Packet> packet = Create<Packet>(kProbeBytes);
        ProbeTag tag;
        tag.Set(seq, nowNs);
        packet->AddPacketTag(tag);
        // With one probe per second, earlier probe bins are closed.
        // Expire earlier sequence IDs to bound memory even during long outages.
        m_pending.clear();
        m_pending[seq] = nowNs;
        const int bin = BinIndex(Simulator::Now().GetSeconds());
        if (bin >= 0)
        {
            m_link->bins[bin].tx++;
            m_link->bins[bin].probeSentTime = Simulator::Now().GetSeconds();
        }
        m_socket->SendTo(packet, 0, InetSocketAddress(m_server, m_port));
        m_sendEvent =
            Simulator::Schedule(Seconds(m_interval), &ProbeClientApp::SendProbe, this);
    }

    void Receive(Ptr<Socket> socket)
    {
        Address from;
        while (auto packet = socket->RecvFrom(from))
        {
            ProbeTag tag;
            if (!packet->PeekPacketTag(tag))
            {
                continue;
            }
            const int arrivalBin = BinIndex(Simulator::Now().GetSeconds());
            auto it = m_pending.find(tag.GetSeq());
            if (it == m_pending.end())
            {
                if (arrivalBin >= 0)
                {
                    m_link->bins[arrivalBin].lateRx++;
                }
                continue;
            }
            const auto txNs = it->second;
            const int sendBin = BinIndex(static_cast<double>(txNs) / 1.0e9);
            const double rttMs = (Simulator::Now().GetNanoSeconds() - txNs) / 1.0e6;
            m_pending.erase(it);
            if (arrivalBin >= 0 && arrivalBin == sendBin)
            {
                auto& b = m_link->bins[arrivalBin];
                b.rx++;
                b.rttSumMs += rttMs;
                b.rttSqSumMs += rttMs * rttMs;
            }
            else if (arrivalBin >= 0)
            {
                m_link->bins[arrivalBin].lateRx++;
            }
        }
    }

    Ptr<Socket> m_socket;
    Ipv4Address m_server;
    uint16_t m_port{0};
    uint32_t m_station{0};
    uint32_t m_sequence{0};
    double m_interval{1.0};
    bool m_running{true};
    LinkData* m_link{nullptr};
    EventId m_sendEvent;
    std::unordered_map<uint32_t, uint64_t> m_pending;
};

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------
std::string g_scenario = "apartment";
std::string g_outCsv = "wifi_trace.csv";
uint32_t g_nStations = 8;
double g_simSeconds = 3600.0;
uint32_t g_seed = 1;
uint32_t g_run = 1;
double g_probeInterval = 1.0;
double g_timeOffsetSeconds = 0.0; // time of day (s after midnight) at t = 0
bool g_neighbourBss = false;
double g_neighbourMbps = 10.0;
// V4 mechanism is explicit: one planned treatment per independent run.
std::string g_mechanism = "reference";
double g_extraNeighbourPeakMbps = 0.0;
double g_obstructionLossDb = 0.0;
std::vector<bool> g_obstructed;
Ptr<MatrixPropagationLossModel> g_obstruction;
Ptr<MobilityModel> g_obstructionAp;
std::vector<Ptr<MobilityModel>> g_obstructionStations;
constexpr double kInterferenceStepSeconds = 10.0;

bool g_injectApOutage = false;
double g_outageStartSeconds = 120.0;
double g_outageDurationSeconds = 30.0;

bool g_injectPowerRamp = false;
bool g_randomizeEvent = false;
double g_forcedOutageProbability = 0.0;
double g_abruptProbability = 0.25;
double g_contextRateRatio = 1.0; // ramp-start rate in busy windows relative to other hours
constexpr double kRampLossMinDb = 15.0;
constexpr double kRampLossMaxDb = 50.0;
double g_rampStartSeconds = 120.0;
double g_rampDownSeconds = 60.0;
double g_rampHoldSeconds = 30.0;
bool g_forceRampOutage = true;
double g_rampOutageDurationSeconds = 30.0;
double g_rampRecoverySeconds = 30.0;
double g_rampLossDb = 35.0;
Ptr<WifiPhy> g_apRampPhy;
double g_rampInitialTxPowerDbm = 16.0206;

// Traffic-generator rates (kb/s per station); also used for offered_load_mbps.
double
BaselineKbps()
{
    return (g_scenario == "iotheavy") ? 180.0 : 35.0;
}

double
EveningKbps()
{
    return (g_scenario == "iotheavy") ? 1800.0 : 450.0;
}

constexpr double kBackupKbps = 700.0;

// ---------------------------------------------------------------------------
// Clock and context
// ---------------------------------------------------------------------------
double
TimeOfDay(double t)
{
    double x = std::fmod(t + g_timeOffsetSeconds, 86400.0);
    return x < 0 ? x + 86400.0 : x;
}

double
HourOf(double t)
{
    return TimeOfDay(t) / 3600.0;
}

bool
EveningWindow(double h)
{
    return h >= 18.0 && h < 23.0;
}

bool
BackupWindow(double h)
{
    return h >= 1.0 && h < 3.0;
}

bool
NeighbourWindow(double h)
{
    return (h >= 11.0 && h < 14.0) || (h >= 19.0 && h < 22.0);
}

double
OfferedLoadMbps(double t)
{
    const double h = HourOf(t);
    double kbps = BaselineKbps();
    if (EveningWindow(h))
    {
        kbps += EveningKbps();
    }
    if (BackupWindow(h))
    {
        kbps += kBackupKbps;
    }
    kbps += kProbeBytes * 8.0 / g_probeInterval / 1000.0;
    return g_nStations * kbps / 1000.0;
}

double
DistanceFor(uint32_t i)
{
    if (g_scenario == "multifloor")
    {
        return 6.0 + 2.0 * i;
    }
    if (g_scenario == "iotheavy")
    {
        return 4.0 + 0.55 * i;
    }
    return 3.0 + 1.25 * i;
}

Vector
NeighbourApPosition()
{
    if (g_scenario == "multifloor")
    {
        return Vector(10.0, 8.0, 1.5);
    }
    if (g_scenario == "iotheavy")
    {
        return Vector(8.0, 6.0, 1.5);
    }
    return Vector(6.0, 5.0, 1.5);
}

// ---------------------------------------------------------------------------
// Injected gradual degradation
// ---------------------------------------------------------------------------
double
RampEnd()
{
    return g_rampStartSeconds + g_rampDownSeconds + g_rampHoldSeconds +
           (g_forceRampOutage ? g_rampOutageDurationSeconds : 0.0) + g_rampRecoverySeconds;
}

double
PowerRampFraction(double t)
{
    if (!(g_injectPowerRamp || g_mechanism == "interference" ||
          g_mechanism == "obstruction") || t < g_rampStartSeconds)
    {
        return 0.0;
    }
    double x = t - g_rampStartSeconds;
    if (x < g_rampDownSeconds)
    {
        return std::clamp(x / g_rampDownSeconds, 0.0, 1.0);
    }
    x -= g_rampDownSeconds;
    if (x < g_rampHoldSeconds)
    {
        return 1.0;
    }
    x -= g_rampHoldSeconds;
    if (g_forceRampOutage)
    {
        if (x < g_rampOutageDurationSeconds)
        {
            return 1.0;
        }
        x -= g_rampOutageDurationSeconds;
    }
    if (x < g_rampRecoverySeconds)
    {
        return 1.0 - std::clamp(x / g_rampRecoverySeconds, 0.0, 1.0);
    }
    return 0.0;
}

void
UpdateApPowerRamp()
{
    if (!g_apRampPhy)
    {
        return;
    }
    const double now = Simulator::Now().GetSeconds();
    const double power = g_rampInitialTxPowerDbm - g_rampLossDb *
        (now + 1e-6 >= RampEnd() ? 0.0 : PowerRampFraction(now));
    g_apRampPhy->SetTxPowerStart(power);
    g_apRampPhy->SetTxPowerEnd(power);
    if (now + 1e-6 < RampEnd())
    {
        Simulator::Schedule(Seconds(std::min(1.0, RampEnd() - now)), &UpdateApPowerRamp);
    }
}

void
RandomizeEvent()
{
    Ptr<UniformRandomVariable> u = CreateObject<UniformRandomVariable>();
    u->SetStream(1000); // fixed stream; the draw changes with --seed/--run
    g_timeOffsetSeconds = u->GetValue(0.0, 86400.0);
    const bool abrupt = u->GetValue(0.0, 1.0) < g_abruptProbability;
    g_rampDownSeconds = u->GetValue(30.0, 180.0);
    g_rampHoldSeconds = u->GetValue(10.0, 90.0);
    g_rampLossDb = u->GetValue(kRampLossMinDb, kRampLossMaxDb);
    g_forceRampOutage = u->GetValue(0.0, 1.0) < g_forcedOutageProbability;
    g_rampOutageDurationSeconds = u->GetValue(10.0, 60.0);
    g_rampRecoverySeconds = u->GetValue(20.0, 60.0);
    const double abruptStartFraction = u->GetValue(0.0, 1.0);
    if (abrupt)
    {
        // Abrupt AP-off with no precursor (AP reboot / power cut).
        g_injectPowerRamp = false;
        g_injectApOutage = true;
        g_outageDurationSeconds = g_rampOutageDurationSeconds;
        const double earliest = 60.0;
        const double latest = g_simSeconds - g_outageDurationSeconds - 60.0;
        if (latest <= earliest)
        {
            NS_FATAL_ERROR("simSeconds is too short for a randomized abrupt event");
        }
        g_outageStartSeconds = earliest + abruptStartFraction * (latest - earliest);
        return;
    }
    const double span = RampEnd() - g_rampStartSeconds;
    const double earliest = 90.0;
    const double latest = g_simSeconds - span - 60.0;
    if (latest <= earliest)
    {
        NS_FATAL_ERROR("simSeconds is too short for a randomized ramp event; use at least "
                       << std::ceil(span + 180.0) << " s");
    }
    g_rampStartSeconds = u->GetValue(earliest, latest);
    // Time of day at which the ramp starts. With contextRateRatio > 1, ramps are
    // that many times more likely to start in the busy windows (evening or
    // neighbouring-BSS activity), giving household context a real effect on risk.
    const double ratio = std::max(1.0, g_contextRateRatio);
    double todStart = 0.0;
    for (int k = 0; k < 10000; ++k)
    {
        todStart = u->GetValue(0.0, 86400.0);
        const double h = todStart / 3600.0;
        const double w = (EveningWindow(h) || NeighbourWindow(h)) ? ratio : 1.0;
        if (u->GetValue(0.0, ratio) < w)
        {
            break;
        }
    }
    g_timeOffsetSeconds = std::fmod(todStart - g_rampStartSeconds + 10 * 86400.0, 86400.0);
}

// Additional loss is imposed on selected AP-station propagation paths in both
// directions; station and AP transmit power remain unchanged.
void
UpdateObstruction()
{
    const double now = Simulator::Now().GetSeconds();
    const double loss = g_obstructionLossDb *
        (now + 1e-6 >= RampEnd() ? 0.0 : PowerRampFraction(now));
    for (uint32_t i = 0; i < g_obstructionStations.size(); ++i)
    {
        if (g_obstructed[i])
        {
            g_obstruction->SetLoss(g_obstructionAp, g_obstructionStations[i], loss, true);
        }
    }
    if (now + 1e-6 < RampEnd())
    {
        Simulator::Schedule(Seconds(std::min(1.0, RampEnd() - now)), &UpdateObstruction);
    }
}

double
ExtraNeighbourMbps(double t)
{
    if (g_mechanism != "interference" || t < g_rampStartSeconds || t >= RampEnd())
    {
        return 0.0;
    }
    // Same left-endpoint step convention used by the actual traffic schedule.
    const double step = std::floor((t - g_rampStartSeconds) / kInterferenceStepSeconds);
    const double start = g_rampStartSeconds + step * kInterferenceStepSeconds;
    return g_extraNeighbourPeakMbps * PowerRampFraction(start);
}

std::string
EventType()
{
    if (g_mechanism == "interference" || g_mechanism == "obstruction")
    {
        return g_mechanism;
    }
    if (g_injectApOutage)
    {
        return "ap_off";
    }
    if (g_injectPowerRamp)
    {
        return g_forceRampOutage ? "ramp_forced_off" : "ramp";
    }
    return "none";
}

// ---------------------------------------------------------------------------
// Measured telemetry (trace sinks; the first argument is the bound station)
// ---------------------------------------------------------------------------
bool
ParseMacHeader(Ptr<const Packet> packet, const MpduInfo& info, WifiMacHeader& hdr)
{
    Ptr<Packet> copy = packet->Copy();
    if (info.type != NORMAL_MPDU)
    {
        AmpduSubframeHeader subframe;
        copy->RemoveHeader(subframe);
    }
    if (copy->GetSize() < 10)
    {
        return false;
    }
    copy->PeekHeader(hdr);
    return true;
}

void
StaSnifferRx(uint32_t sta,
             Ptr<const Packet> packet,
             uint16_t /* channelFreqMhz */,
             WifiTxVector /* txVector */,
             MpduInfo aMpdu,
             SignalNoiseDbm signalNoise,
             uint16_t /* staId */)
{
    WifiMacHeader hdr;
    if (!ParseMacHeader(packet, aMpdu, hdr) || hdr.GetAddr2() != g_apMac)
    {
        return; // keep only frames transmitted by the home AP (beacons, data, mgmt)
    }
    const int bin = BinIndex(Simulator::Now().GetSeconds());
    if (bin < 0)
    {
        return;
    }
    auto& b = (*g_links)[sta].bins[bin];
    b.apFrames++;
    b.rssiSumDbm += signalNoise.signal;
    b.snrSumDb += signalNoise.signal - signalNoise.noise;
}

// AP-side measurement is separate from legacy station-side downlink telemetry.
// Only successfully decoded uplink data MPDUs addressed to our AP are counted.
void
ApSnifferRx(Ptr<const Packet> packet,
            uint16_t /* channelFreqMhz */,
            WifiTxVector /* txVector */,
            MpduInfo aMpdu,
            SignalNoiseDbm signalNoise,
            uint16_t /* staId */)
{
    WifiMacHeader hdr;
    if (!ParseMacHeader(packet, aMpdu, hdr) || !hdr.HasData() || hdr.GetAddr1() != g_apMac)
    {
        return;
    }
    const auto pos = std::find(g_staMacs.begin(), g_staMacs.end(), hdr.GetAddr2());
    const int bin = BinIndex(Simulator::Now().GetSeconds());
    if (pos == g_staMacs.end() || bin < 0)
    {
        return;
    }
    auto& b = (*g_links)[static_cast<size_t>(pos - g_staMacs.begin())].bins[bin];
    b.uplinkFrames++;
    b.uplinkRssiSumDbm += signalNoise.signal;
    b.uplinkSinrSumDb += signalNoise.signal - signalNoise.noise;
}

void
StaSnifferTx(uint32_t sta,
             Ptr<const Packet> packet,
             uint16_t /* channelFreqMhz */,
             WifiTxVector txVector,
             MpduInfo aMpdu,
             uint16_t /* staId */)
{
    WifiMacHeader hdr;
    if (!ParseMacHeader(packet, aMpdu, hdr) || !hdr.HasData() || hdr.GetAddr1() != g_apMac)
    {
        return;
    }
    const int bin = BinIndex(Simulator::Now().GetSeconds());
    if (bin < 0)
    {
        return;
    }
    auto& link = (*g_links)[sta];
    auto& b = link.bins[bin];
    b.txDataMpdus++;
    if (hdr.IsRetry())
    {
        b.txRetryMpdus++;
    }
    const double rateMbps = txVector.GetMode().GetDataRate(txVector) / 1.0e6;
    b.txRateSumMbps += rateMbps;
    if (link.lastTxRateMbps > 0.0 && rateMbps < link.lastTxRateMbps - 1e-9)
    {
        b.rateDownshifts++;
    }
    link.lastTxRateMbps = rateMbps;
}

void
StaPhyState(uint32_t sta, Time start, Time duration, WifiPhyState state)
{
    if (state != WifiPhyState::CCA_BUSY && state != WifiPhyState::RX &&
        state != WifiPhyState::TX)
    {
        return;
    }
    auto& bins = (*g_links)[sta].bins;
    double s = start.GetSeconds();
    const double e = s + duration.GetSeconds();
    while (s < e)
    {
        const int bin = BinIndex(s);
        if (bin < 0)
        {
            return;
        }
        const double binEnd = (bin + 1) * kBinSeconds;
        const double piece = std::min(e, binEnd) - s;
        bins[bin].busySeconds += piece;
        s += piece;
    }
}

void
StaAssoc(uint32_t sta, Mac48Address /* bssid */)
{
    (*g_links)[sta].assocChanges.emplace_back(Simulator::Now().GetSeconds(), true);
}

void
StaDeAssoc(uint32_t sta, Mac48Address /* bssid */)
{
    auto& link = (*g_links)[sta];
    link.assocChanges.emplace_back(Simulator::Now().GetSeconds(), false);
    const int bin = BinIndex(Simulator::Now().GetSeconds());
    if (bin >= 0)
    {
        link.bins[bin].deassocEvents++;
    }
}

// Fraction of [t0, t1) during which the station was associated.
double
AssocFraction(const std::vector<std::pair<double, bool>>& changes,
              size_t& cursor,
              bool& state,
              double t0,
              double t1)
{
    double associated = 0.0;
    double s = t0;
    while (cursor < changes.size() && changes[cursor].first < t1)
    {
        const double ct = std::max(changes[cursor].first, t0);
        if (state)
        {
            associated += ct - s;
        }
        s = ct;
        state = changes[cursor].second;
        ++cursor;
    }
    if (state)
    {
        associated += t1 - s;
    }
    return associated / (t1 - t0);
}

// ---------------------------------------------------------------------------
// CSV output
// ---------------------------------------------------------------------------
void
WriteCsv(const std::vector<LinkData>& links)
{
    std::ofstream out(g_outCsv);
    if (!out)
    {
        NS_FATAL_ERROR("Cannot open output CSV: " << g_outCsv);
    }
    out << "run_id,scenario,seed,station_id,timestamp_s,time_of_day_s,bin_s,distance_m,"
           "occupancy,active_stations,offered_load_mbps,scheduled_task,interference_context,"
           "probe_tx,probe_rx,delivery_ratio,loss_ratio,rtt_mean_ms,rtt_std_ms,"
           "rssi_dbm,snr_db,ap_frames_rx,tx_data_mpdus,retry_ratio,phy_rate_mbps,"
           "rate_downshifts,busy_ratio,assoc_fraction,associated,deassoc_events,"
           "outage_label,outage_onset,abrupt_failure,"
           "event_type,injected_failure,injection_start_s,scheduled_outage_start_s,"
           "power_ramp_fraction,ramp_down_s,ramp_hold_s,ramp_loss_db,forced_outage,ramp_end_s,"
           "bin_end_s,probe_sent_time_s,late_probe_rx,outage_observed,first_missed_probe_s,"
           "confirmation_time_s,downlink_rssi_dbm,downlink_sinr_db,ap_uplink_rssi_dbm,"
           "ap_uplink_sinr_db,ap_uplink_frames_rx,mechanism,degradation_fraction,"
           "obstruction_selected,obstruction_extra_loss_db,interference_extra_mbps,"
           "interference_peak_mbps,obstruction_peak_loss_db\n";
    out << std::fixed << std::setprecision(6);

    const std::string eventType = EventType();
    const bool gradual = g_injectPowerRamp || g_mechanism == "interference" ||
                         g_mechanism == "obstruction";
    const double injectionStart =
        g_injectApOutage ? g_outageStartSeconds : (gradual ? g_rampStartSeconds : kNaN);
    const double scheduledOutageStart =
        g_injectApOutage
            ? g_outageStartSeconds
            : (g_injectPowerRamp && g_forceRampOutage
                   ? g_rampStartSeconds + g_rampDownSeconds + g_rampHoldSeconds
                   : kNaN);
    const double rampDown = gradual ? g_rampDownSeconds : kNaN;
    const double rampHold = gradual ? g_rampHoldSeconds : kNaN;
    const double rampLoss = g_injectPowerRamp ? g_rampLossDb : kNaN;
    const int forced = g_injectApOutage ? 1 : (g_injectPowerRamp && g_forceRampOutage ? 1 : 0);
    const double rampEnd = gradual ? RampEnd() : kNaN;

    for (const auto& link : links)
    {
        bool previousOutage = false;
        size_t assocCursor = 0;
        bool assocState = false;
        for (uint32_t i = 0; i < link.bins.size(); ++i)
        {
            const double t = i * kBinSeconds;
            const auto& b = link.bins[i];
            const double dr = b.tx ? std::min(1.0, static_cast<double>(b.rx) / b.tx) : 1.0;
            // Five continuous seconds with probes sent and none answered is the
            // operational outage definition used by the notebook.
            bool outage = false;
            const uint32_t minBins = 5;
            if (i + 1 >= minBins)
            {
                outage = true;
                for (uint32_t j = i + 1 - minBins; j <= i; ++j)
                {
                    if (link.bins[j].tx == 0 || link.bins[j].rx > 0)
                    {
                        outage = false;
                        break;
                    }
                }
            }
            const bool onset = outage && !previousOutage;
            previousOutage = outage;

            const double tod = TimeOfDay(t);
            const double hour = tod / 3600.0;
            const int occupancy =
                (hour >= 8.0 && hour < 18.0) ? 1 : ((hour >= 23.0 || hour < 6.0) ? 2 : 1);
            const int scheduled = BackupWindow(hour) ? 1 : 0;
            const int interference = (g_neighbourBss && NeighbourWindow(hour)) ? 1 : 0;

            const double rssi = b.apFrames ? b.rssiSumDbm / b.apFrames : kNaN;
            const double snr = b.apFrames ? b.snrSumDb / b.apFrames : kNaN;
            const double retry =
                b.txDataMpdus ? static_cast<double>(b.txRetryMpdus) / b.txDataMpdus : kNaN;
            const double phyRate = b.txDataMpdus ? b.txRateSumMbps / b.txDataMpdus : kNaN;
            const double busy = std::min(1.0, b.busySeconds / kBinSeconds);
            const double assoc =
                AssocFraction(link.assocChanges, assocCursor, assocState, t, t + kBinSeconds);

            const double rttMean = b.rx ? b.rttSumMs / b.rx : kNaN;
            const double rttVar =
                b.rx ? std::max(0.0, b.rttSqSumMs / b.rx - rttMean * rttMean) : 0.0;

            const bool apOutageActive = g_injectApOutage && t >= g_outageStartSeconds &&
                                        t < g_outageStartSeconds + g_outageDurationSeconds;
            const bool rampActive = gradual && t >= g_rampStartSeconds && t < rampEnd;
            const bool injectedFailure = apOutageActive || rampActive;
            // An injected AP-off outage has no precursor by construction.
            const bool abrupt = outage && g_injectApOutage && t >= g_outageStartSeconds &&
                                t < g_outageStartSeconds + g_outageDurationSeconds + 5.0;

            out << g_run << ',' << g_scenario << ',' << link.runSeed << ',' << link.station << ','
                << t << ',' << tod << ',' << kBinSeconds << ',' << link.distanceM << ','
                << occupancy << ',' << g_nStations << ',' << OfferedLoadMbps(t) << ','
                << scheduled << ',' << interference << ',' << b.tx << ',' << b.rx << ',' << dr
                << ',' << (1.0 - dr) << ',' << rttMean << ',' << std::sqrt(rttVar) << ',' << rssi
                << ',' << snr << ',' << b.apFrames << ',' << b.txDataMpdus << ',' << retry << ','
                << phyRate << ',' << b.rateDownshifts << ',' << busy << ',' << assoc << ','
                << (assoc >= 0.999 ? 1 : 0) << ',' << b.deassocEvents << ',' << (outage ? 1 : 0)
                << ',' << (onset ? 1 : 0) << ',' << (abrupt ? 1 : 0) << ',' << eventType << ','
                << (injectedFailure ? 1 : 0) << ',' << injectionStart << ','
                << scheduledOutageStart << ',' << (g_injectPowerRamp ? PowerRampFraction(t) : 0.0)
                << ',' << rampDown << ',' << rampHold << ',' << rampLoss << ',' << forced << ','
                << rampEnd << ',' << t + kBinSeconds << ',' << b.probeSentTime << ','
                << b.lateRx << ',' << (outage ? 1 : 0) << ','
                << (onset ? link.bins[i - 4].probeSentTime : kNaN) << ','
                << (onset ? t + kBinSeconds : kNaN) << ',' << rssi << ',' << snr << ','
                << (b.uplinkFrames ? b.uplinkRssiSumDbm / b.uplinkFrames : kNaN) << ','
                << (b.uplinkFrames ? b.uplinkSinrSumDb / b.uplinkFrames : kNaN) << ','
                << b.uplinkFrames << ',' << g_mechanism << ',' << PowerRampFraction(t) << ','
                << (g_obstructed[link.station] ? 1 : 0) << ','
                << (g_obstructed[link.station] ? g_obstructionLossDb * PowerRampFraction(t) : 0.0)
                << ',' << ExtraNeighbourMbps(t) << ',' << g_extraNeighbourPeakMbps << ','
                << g_obstructionLossDb << "\n";
        }
    }
    std::cout << "Wrote " << g_outCsv << " for " << links.size() << " links (event_type="
              << eventType << ", time_offset_s=" << g_timeOffsetSeconds << ")\n";
}
} // namespace

int
main(int argc, char* argv[])
{
    CommandLine cmd(__FILE__);
    cmd.AddValue("mechanism", "reference, power_ramp, interference, obstruction, ap_off",
                 g_mechanism);
    cmd.AddValue("scenario", "apartment, multifloor, or iotheavy", g_scenario);
    cmd.AddValue("outCsv", "Per-link time-bin CSV output", g_outCsv);
    cmd.AddValue("nStations", "Number of IoT stations", g_nStations);
    cmd.AddValue("simSeconds", "Simulation duration in seconds", g_simSeconds);
    cmd.AddValue("seed", "Random seed", g_seed);
    cmd.AddValue("run", "Run identifier (ns-3 RngRun)", g_run);
    cmd.AddValue("probeInterval", "UDP probe interval in seconds", g_probeInterval);
    cmd.AddValue("timeOffset", "Time of day at t=0, seconds after midnight", g_timeOffsetSeconds);
    cmd.AddValue("neighbourBss",
                 "Add a co-channel neighbouring BSS active in the interference windows",
                 g_neighbourBss);
    cmd.AddValue("neighbourMbps", "Neighbouring-BSS offered load during its windows",
                 g_neighbourMbps);
    cmd.AddValue("injectApOutage", "Inject an abrupt AP PHY outage (test runs only)",
                 g_injectApOutage);
    cmd.AddValue("outageStart", "Injected AP outage start time in seconds", g_outageStartSeconds);
    cmd.AddValue("outageDuration", "Injected AP outage duration in seconds",
                 g_outageDurationSeconds);
    cmd.AddValue("injectPowerRamp", "Inject gradual AP power degradation", g_injectPowerRamp);
    cmd.AddValue("randomizeEvent",
                 "Draw the event kind (ramp or abrupt AP-off), time offset, ramp timing, shape "
                 "and power loss from the run's RNG (overrides the ramp/outage options)",
                 g_randomizeEvent);
    cmd.AddValue("abruptProbability",
                 "With randomizeEvent, probability that the run is an abrupt AP-off event",
                 g_abruptProbability);
    cmd.AddValue("contextRateRatio",
                 "With randomizeEvent, how many times more likely a ramp is to start in the "
                 "busy windows (18-23 h, 11-14 h) than at other hours; 1 = no context effect",
                 g_contextRateRatio);
    cmd.AddValue("forcedOutageProbability",
                 "With randomizeEvent, probability that a ramp ends in a forced AP-off phase "
                 "(v2 behaviour; default 0)",
                 g_forcedOutageProbability);
    cmd.AddValue("rampStart", "Power ramp start in seconds", g_rampStartSeconds);
    cmd.AddValue("rampDown", "Power ramp-down duration in seconds", g_rampDownSeconds);
    cmd.AddValue("rampHold", "Low-power hold duration in seconds", g_rampHoldSeconds);
    cmd.AddValue("forceRampOutage", "Turn the AP radio off after the ramp/hold phase",
                 g_forceRampOutage);
    cmd.AddValue("rampOutageDuration", "Duration of the forced AP-off phase",
                 g_rampOutageDurationSeconds);
    cmd.AddValue("rampRecovery", "Power recovery duration in seconds", g_rampRecoverySeconds);
    cmd.AddValue("rampLossDb", "Total transmit-power reduction in dB", g_rampLossDb);
    cmd.Parse(argc, argv);

    if (g_mechanism != "reference" && g_mechanism != "power_ramp" &&
        g_mechanism != "interference" && g_mechanism != "obstruction" &&
        g_mechanism != "ap_off")
    {
        NS_FATAL_ERROR("Unknown V4 mechanism: " << g_mechanism);
    }
    if (g_scenario != "apartment" && g_scenario != "multifloor" && g_scenario != "iotheavy")
    {
        NS_FATAL_ERROR("Unknown scenario: " << g_scenario);
    }
    // Manifest is authoritative: no random mixing of mechanisms or forced outages.
    g_injectApOutage = false;
    g_injectPowerRamp = g_mechanism != "reference";
    g_randomizeEvent = g_injectPowerRamp;
    g_abruptProbability = g_mechanism == "ap_off" ? 1.0 : 0.0;
    g_forcedOutageProbability = 0.0;
    g_forceRampOutage = false;
    g_neighbourBss = true;
    if (g_nStations != 8 || g_simSeconds < 20 || g_probeInterval != 1.0 ||
        std::floor(g_simSeconds) != g_simSeconds)
    {
        NS_FATAL_ERROR("V4 requires 8 stations, integer simSeconds>=20 and probeInterval=1");
    }
    if (g_injectApOutage && g_injectPowerRamp)
    {
        NS_FATAL_ERROR("Select one injected failure mode per run");
    }
    if (g_randomizeEvent && !g_injectPowerRamp)
    {
        NS_FATAL_ERROR("randomizeEvent requires injectPowerRamp=1");
    }
    if (g_contextRateRatio <= 0)
    {
        NS_FATAL_ERROR("contextRateRatio must be positive");
    }
    if (g_forcedOutageProbability < 0 || g_forcedOutageProbability > 1 ||
        g_abruptProbability < 0 || g_abruptProbability > 1)
    {
        NS_FATAL_ERROR("forcedOutageProbability and abruptProbability must be in [0, 1]");
    }

    RngSeedManager::SetSeed(g_seed);
    RngSeedManager::SetRun(g_run);
    if (g_randomizeEvent)
    {
        RandomizeEvent();
    }
    g_timeOffsetSeconds = TimeOfDay(0.0); // normalise to [0, 86400)
    g_obstructed.assign(g_nStations, false);
    Ptr<UniformRandomVariable> severity = CreateObject<UniformRandomVariable>();
    severity->SetStream(1001);
    if (g_mechanism == "interference")
    {
        g_injectPowerRamp = false;
        g_extraNeighbourPeakMbps = severity->GetValue(20.0, 100.0);
    }
    if (g_mechanism == "obstruction")
    {
        g_injectPowerRamp = false;
        g_obstructionLossDb = severity->GetValue(15.0, 50.0);
        std::vector<uint32_t> order;
        for (uint32_t i = 0; i < g_nStations; ++i) order.push_back(i);
        const uint32_t affected = severity->GetInteger(3, 6);
        for (uint32_t i = 0; i < affected; ++i)
        {
            const uint32_t j = severity->GetInteger(i, g_nStations - 1);
            std::swap(order[i], order[j]);
            g_obstructed[order[i]] = true;
        }
    }

    if (g_injectApOutage &&
        (g_outageStartSeconds < 0 || g_outageDurationSeconds <= 0 ||
         g_outageStartSeconds + g_outageDurationSeconds >= g_simSeconds))
    {
        NS_FATAL_ERROR("Injected outage must start >=0, have positive duration, "
                       "and end before simSeconds so recovery can be observed");
    }
    if ((g_injectPowerRamp || g_mechanism == "interference" || g_mechanism == "obstruction") &&
        (g_rampStartSeconds < 0 || g_rampDownSeconds <= 0 || g_rampHoldSeconds <= 0 ||
         (g_forceRampOutage && g_rampOutageDurationSeconds < 5.0) || g_rampRecoverySeconds <= 0 ||
         g_rampLossDb <= 0 || RampEnd() >= g_simSeconds))
    {
        NS_FATAL_ERROR("Ramp/outage/recovery phases must be positive, forced outage at least "
                       "5 s, and finish before simSeconds");
    }
    const uint32_t nBins = static_cast<uint32_t>(std::ceil(g_simSeconds / kBinSeconds));

    NodeContainer ap;
    ap.Create(1);
    NodeContainer stations;
    stations.Create(g_nStations);
    YansWifiPhyHelper phy;
    // Match YansWifiChannelHelper::Default() (log-distance + constant-speed).
    // Extra obstruction attenuation is chained on top with zero default loss.
    Ptr<YansWifiChannel> channel = CreateObject<YansWifiChannel>();
    auto logDistance = CreateObject<LogDistancePropagationLossModel>();
    if (g_mechanism == "obstruction")
    {
        g_obstruction = CreateObject<MatrixPropagationLossModel>();
        g_obstruction->SetDefaultLoss(0.0);
        logDistance->SetNext(g_obstruction);
    }
    channel->SetPropagationLossModel(logDistance);
    channel->SetPropagationDelayModel(CreateObject<ConstantSpeedPropagationDelayModel>());
    phy.SetChannel(channel);
    WifiHelper wifi;
    wifi.SetStandard(WIFI_STANDARD_80211ax);
    wifi.SetRemoteStationManager("ns3::MinstrelHtWifiManager");
    WifiMacHelper mac;
    Ssid ssid("smart-home");
    mac.SetType("ns3::ApWifiMac", "Ssid", SsidValue(ssid));
    NetDeviceContainer apDev = wifi.Install(phy, mac, ap);
    mac.SetType("ns3::StaWifiMac", "Ssid", SsidValue(ssid), "ActiveProbing", BooleanValue(false));
    NetDeviceContainer staDevs = wifi.Install(phy, mac, stations);
    g_apMac = Mac48Address::ConvertFrom(apDev.Get(0)->GetAddress());
    for (uint32_t i = 0; i < g_nStations; ++i)
    {
        g_staMacs.push_back(Mac48Address::ConvertFrom(staDevs.Get(i)->GetAddress()));
    }

    MobilityHelper mobility;
    Ptr<ListPositionAllocator> positions = CreateObject<ListPositionAllocator>();
    positions->Add(Vector(0.0, 0.0, 1.5));
    for (uint32_t i = 0; i < g_nStations; ++i)
    {
        positions->Add(Vector(DistanceFor(i), 0.8 * (i % 3), 1.2));
    }
    mobility.SetPositionAllocator(positions);
    mobility.SetMobilityModel("ns3::ConstantPositionMobilityModel");
    mobility.Install(ap);
    mobility.Install(stations);
    g_obstructionAp = ap.Get(0)->GetObject<MobilityModel>();
    for (uint32_t i = 0; i < g_nStations; ++i)
        g_obstructionStations.push_back(stations.Get(i)->GetObject<MobilityModel>());

    InternetStackHelper internet;
    internet.Install(ap);
    internet.Install(stations);
    Ipv4AddressHelper address;
    address.SetBase("10.1.0.0", "255.255.255.0");
    Ipv4InterfaceContainer apIf = address.Assign(apDev);
    Ipv4InterfaceContainer staIf = address.Assign(staDevs);

    auto server = CreateObject<ProbeServerApp>();
    server->Setup(kPort);
    ap.Get(0)->AddApplication(server);
    server->SetStartTime(Seconds(0.1));
    server->SetStopTime(Seconds(g_simSeconds));

    std::vector<LinkData> links(g_nStations);
    g_links = &links;
    auto homeApWifi = DynamicCast<WifiNetDevice>(apDev.Get(0));
    NS_ABORT_MSG_IF(!homeApWifi, "Missing home AP WifiNetDevice");
    NS_ABORT_MSG_IF(!homeApWifi->GetPhy()->TraceConnectWithoutContext(
        "MonitorSnifferRx", MakeCallback(&ApSnifferRx)), "AP MonitorSnifferRx hook failed");
    for (uint32_t i = 0; i < g_nStations; ++i)
    {
        links[i].station = i;
        links[i].distanceM = DistanceFor(i);
        links[i].runSeed = g_seed;
        links[i].bins.resize(nBins);

        // Measured telemetry at the station.
        Ptr<WifiNetDevice> staWifi = DynamicCast<WifiNetDevice>(staDevs.Get(i));
        NS_ABORT_MSG_IF(!staWifi, "Could not get station WifiNetDevice");
        Ptr<WifiPhy> staPhy = staWifi->GetPhy();
        staPhy->TraceConnectWithoutContext("MonitorSnifferRx",
                                           MakeBoundCallback(&StaSnifferRx, i));
        staPhy->TraceConnectWithoutContext("MonitorSnifferTx",
                                           MakeBoundCallback(&StaSnifferTx, i));
        staPhy->GetState()->TraceConnectWithoutContext("State",
                                                       MakeBoundCallback(&StaPhyState, i));
        Ptr<StaWifiMac> staMac = DynamicCast<StaWifiMac>(staWifi->GetMac());
        NS_ABORT_MSG_IF(!staMac, "Could not get StaWifiMac");
        staMac->TraceConnectWithoutContext("Assoc", MakeBoundCallback(&StaAssoc, i));
        staMac->TraceConnectWithoutContext("DeAssoc", MakeBoundCallback(&StaDeAssoc, i));

        auto client = CreateObject<ProbeClientApp>();
        client->Setup(apIf.GetAddress(0), kPort, i, g_probeInterval, &links[i]);
        stations.Get(i)->AddApplication(client);
        client->SetStartTime(Seconds(1.0 + 0.05 * i));
        client->SetStopTime(Seconds(g_simSeconds - 1.0));

        // Background UDP traffic: continuous low-rate IoT baseline plus evening
        // and backup bursts placed on the shifted time-of-day clock.
        const uint16_t trafficPort = static_cast<uint16_t>(9100 + i);
        PacketSinkHelper sink("ns3::UdpSocketFactory",
                              InetSocketAddress(Ipv4Address::GetAny(), trafficPort));
        auto sinkApps = sink.Install(ap.Get(0));
        sinkApps.Start(Seconds(0.1));
        sinkApps.Stop(Seconds(g_simSeconds));
        const Ipv4Address apAddress = apIf.GetAddress(0);
        const double appStart = 1.2 + 0.03 * i;
        OnOffHelper baseTraffic("ns3::UdpSocketFactory", InetSocketAddress(apAddress, trafficPort));
        baseTraffic.SetAttribute(
            "DataRate",
            DataRateValue(DataRate(static_cast<uint64_t>(BaselineKbps() * 1000.0))));
        baseTraffic.SetAttribute("PacketSize", UintegerValue(512));
        baseTraffic.SetAttribute("OnTime", StringValue("ns3::ConstantRandomVariable[Constant=1]"));
        baseTraffic.SetAttribute("OffTime", StringValue("ns3::ConstantRandomVariable[Constant=0]"));
        auto baseApps = baseTraffic.Install(stations.Get(i));
        baseApps.Start(Seconds(appStart));
        baseApps.Stop(Seconds(g_simSeconds - 1.0));

        auto addBurst = [&](double start, double stop, double kbps) {
            start = std::max(start, appStart);
            stop = std::min(stop, g_simSeconds - 0.5);
            if (stop <= start)
            {
                return;
            }
            OnOffHelper burst("ns3::UdpSocketFactory", InetSocketAddress(apAddress, trafficPort));
            burst.SetAttribute("DataRate",
                               DataRateValue(DataRate(static_cast<uint64_t>(kbps * 1000.0))));
            burst.SetAttribute("PacketSize", UintegerValue(1200));
            burst.SetAttribute("OnTime", StringValue("ns3::ConstantRandomVariable[Constant=1]"));
            burst.SetAttribute("OffTime", StringValue("ns3::ConstantRandomVariable[Constant=0]"));
            auto apps = burst.Install(stations.Get(i));
            apps.Start(Seconds(start));
            apps.Stop(Seconds(stop));
        };
        for (int k = -1;; ++k)
        {
            const double dayStart = k * 86400.0 - g_timeOffsetSeconds; // sim time of midnight
            if (dayStart >= g_simSeconds)
            {
                break;
            }
            addBurst(dayStart + 18.0 * 3600.0, dayStart + 23.0 * 3600.0, EveningKbps());
            addBurst(dayStart + 1.0 * 3600.0, dayStart + 3.0 * 3600.0, kBackupKbps);
        }
    }

    if (g_neighbourBss)
    {
        // Co-channel neighbouring BSS (one AP, one client) that is busy during
        // the interference_context windows: real airtime contention.
        NodeContainer nb;
        nb.Create(2);
        Ssid nbSsid("neighbour");
        mac.SetType("ns3::ApWifiMac", "Ssid", SsidValue(nbSsid));
        NetDeviceContainer nbApDev = wifi.Install(phy, mac, nb.Get(0));
        mac.SetType("ns3::StaWifiMac",
                    "Ssid",
                    SsidValue(nbSsid),
                    "ActiveProbing",
                    BooleanValue(false));
        NetDeviceContainer nbStaDev = wifi.Install(phy, mac, nb.Get(1));
        Ptr<ListPositionAllocator> nbPos = CreateObject<ListPositionAllocator>();
        const Vector nbAp = NeighbourApPosition();
        nbPos->Add(nbAp);
        nbPos->Add(Vector(nbAp.x + 2.0, nbAp.y + 1.0, 1.2));
        MobilityHelper nbMobility;
        nbMobility.SetPositionAllocator(nbPos);
        nbMobility.SetMobilityModel("ns3::ConstantPositionMobilityModel");
        nbMobility.Install(nb);
        internet.Install(nb);
        Ipv4AddressHelper nbAddress;
        nbAddress.SetBase("10.2.0.0", "255.255.255.0");
        Ipv4InterfaceContainer nbApIf = nbAddress.Assign(nbApDev);
        nbAddress.Assign(nbStaDev);
        const uint16_t nbPort = 9900;
        PacketSinkHelper nbSink("ns3::UdpSocketFactory",
                                InetSocketAddress(Ipv4Address::GetAny(), nbPort));
        auto nbSinkApps = nbSink.Install(nb.Get(0));
        nbSinkApps.Start(Seconds(0.1));
        nbSinkApps.Stop(Seconds(g_simSeconds));
        auto addNeighbour = [&](double start, double stop, double mbps) {
            start = std::max(start, 1.5);
            stop = std::min(stop, g_simSeconds - 0.5);
            if (stop <= start || mbps <= 0.0)
            {
                return;
            }
            OnOffHelper onoff("ns3::UdpSocketFactory",
                              InetSocketAddress(nbApIf.GetAddress(0), nbPort));
            onoff.SetAttribute(
                "DataRate",
                DataRateValue(DataRate(static_cast<uint64_t>(mbps * 1.0e6))));
            onoff.SetAttribute("PacketSize", UintegerValue(1400));
            onoff.SetAttribute("OnTime", StringValue("ns3::ConstantRandomVariable[Constant=1]"));
            onoff.SetAttribute("OffTime", StringValue("ns3::ConstantRandomVariable[Constant=0]"));
            auto apps = onoff.Install(nb.Get(1));
            apps.Start(Seconds(start));
            apps.Stop(Seconds(stop));
        };
        for (int k = -1;; ++k)
        {
            const double dayStart = k * 86400.0 - g_timeOffsetSeconds;
            if (dayStart >= g_simSeconds)
            {
                break;
            }
            addNeighbour(dayStart + 11.0 * 3600.0, dayStart + 14.0 * 3600.0, g_neighbourMbps);
            addNeighbour(dayStart + 19.0 * 3600.0, dayStart + 22.0 * 3600.0, g_neighbourMbps);
        }
        if (g_mechanism == "interference")
        {
            // Actual extra co-channel traffic, not a synthetic feature or AP-power change.
            for (double t = g_rampStartSeconds; t < RampEnd(); t += kInterferenceStepSeconds)
            {
                addNeighbour(t, std::min(t + kInterferenceStepSeconds, RampEnd()),
                             ExtraNeighbourMbps(t + 1e-6));
            }
        }
    }
    if (g_mechanism == "obstruction")
    {
        Simulator::Schedule(Seconds(g_rampStartSeconds), &UpdateObstruction);
    }
    // V3 FlowMonitor results were not exported; omit unused bookkeeping in V4.
    if (g_injectApOutage)
    {
        // Test-only controlled outage: disable then restore the AP radio.
        Ptr<WifiNetDevice> apWifi = DynamicCast<WifiNetDevice>(apDev.Get(0));
        NS_ABORT_MSG_IF(!apWifi, "Could not get the AP WifiNetDevice");
        Ptr<WifiPhy> apPhy = apWifi->GetPhy();
        Simulator::Schedule(Seconds(g_outageStartSeconds), &WifiPhy::SetOffMode, apPhy);
        Simulator::Schedule(Seconds(g_outageStartSeconds + g_outageDurationSeconds),
                            &WifiPhy::ResumeFromOff,
                            apPhy);
    }
    if (g_injectPowerRamp)
    {
        Ptr<WifiNetDevice> apWifi = DynamicCast<WifiNetDevice>(apDev.Get(0));
        NS_ABORT_MSG_IF(!apWifi, "Could not get the AP WifiNetDevice");
        g_apRampPhy = apWifi->GetPhy();
        g_rampInitialTxPowerDbm = g_apRampPhy->GetTxPowerStart();
        Simulator::Schedule(Seconds(g_rampStartSeconds), &UpdateApPowerRamp);
        if (g_forceRampOutage)
        {
            const double outageTime = g_rampStartSeconds + g_rampDownSeconds + g_rampHoldSeconds;
            Simulator::Schedule(Seconds(outageTime), &WifiPhy::SetOffMode, g_apRampPhy);
            Simulator::Schedule(Seconds(outageTime + g_rampOutageDurationSeconds),
                                &WifiPhy::ResumeFromOff,
                                g_apRampPhy);
        }
    }
    Simulator::Stop(Seconds(g_simSeconds));
    Simulator::Run();

    WriteCsv(links);
    Simulator::Destroy();
    g_links = nullptr;
    return 0;
}
