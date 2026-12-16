import SwiftUI

/// Single-screen Czech UI for FrameMotion following plain-language copy
/// and high-contrast light/dark design guidelines.
struct ContentView: View {
    @ObservedObject var controller: MotionController
    @FocusState private var isHostFieldFocused: Bool

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    statusHeroCard

                    if controller.showLocationDeniedWarning {
                        locationWarningCard
                    }

                    primaryActionSection
                    targetCard
                    modeAndBackgroundCard
                    detailsCard
                }
                .padding(.horizontal, 16)
                .padding(.vertical, 12)
            }
            .scrollDismissesKeyboard(.interactively)
            .background(Color(.systemGroupedBackground).ignoresSafeArea())
            .navigationTitle("FrameMotion")
            .navigationBarTitleDisplayMode(.large)
        }
    }

    // MARK: - Status Hero Card

    private var statusHeroCard: some View {
        let model = StatusHeroModel.make(from: controller.screenStatus)

        return VStack(alignment: .leading, spacing: 12) {
            HStack(spacing: 8) {
                StatusPill(
                    title: model.badgeText,
                    systemImage: model.badgeIcon,
                    tint: model.tint,
                    showsSpinner: model.showsSpinner
                )
                if model.showsSyntheticBadge {
                    StatusPill(
                        title: "Zkušební pohyb",
                        systemImage: "waveform.path",
                        tint: .purple,
                        showsSpinner: false
                    )
                }
                Spacer(minLength: 0)
            }

            if let metricText = model.heroMetric {
                Text(metricText)
                    .font(.system(.largeTitle, design: .rounded).weight(.semibold))
                    .monospacedDigit()
                    .foregroundStyle(.primary)
            }

            Text(model.title)
                .font(model.heroMetric == nil ? .title3.weight(.semibold) : .headline)
                .foregroundStyle(.primary)

            Text(model.subtitle)
                .font(.subheadline)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)

            if let actionTitle = model.secondaryActionTitle {
                Button {
                    handleHeroSecondaryAction(model.secondaryActionKind)
                } label: {
                    Text(actionTitle)
                        .font(.subheadline.weight(.medium))
                        .frame(maxWidth: .infinity, minHeight: 44)
                }
                .buttonStyle(.bordered)
                .tint(model.tint)
                .padding(.top, 2)
            }
        }
        .padding(16)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(cardBackground)
        .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
    }

    // MARK: - Non-blocking Location Permission Warning

    private var locationWarningCard: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 8) {
                Image(systemName: "location.slash.fill")
                    .foregroundStyle(.orange)
                    .accessibilityHidden(true)
                Text("Přenos se na pozadí zastaví")
                    .font(.subheadline.weight(.semibold))
                    .foregroundStyle(.primary)
            }

            Text("Bez přístupu k poloze iOS pozastaví odesílání po přepnutí do jiné aplikace. Povolte ho v Nastavení → Soukromí → Polohové služby.")
                .font(.footnote)
                .foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)

            Button {
                controller.openSystemSettings()
            } label: {
                Text("Otevřít Nastavení")
                    .font(.subheadline.weight(.medium))
                    .frame(maxWidth: .infinity, minHeight: 44)
            }
            .buttonStyle(.bordered)
            .tint(.orange)
        }
        .padding(16)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(cardBackground)
        .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
    }

    // MARK: - Primary Action (one primary button on screen)

    private var primaryActionSection: some View {
        VStack(alignment: .leading, spacing: 8) {
            if let reason = controller.primaryActionDisabledReason {
                Text(reason)
                    .font(.footnote)
                    .foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                    .padding(.horizontal, 4)
            }

            Button {
                isHostFieldFocused = false
                controller.toggleStreaming()
            } label: {
                HStack(spacing: 8) {
                    Image(systemName: controller.isRunning ? "stop.fill" : "play.fill")
                    Text(controller.isRunning ? "Zastavit odesílání" : "Spustit odesílání")
                        .font(.headline)
                }
                .frame(maxWidth: .infinity, minHeight: 52)
            }
            .buttonStyle(.borderedProminent)
            .tint(controller.isRunning ? .red : .accentColor)
            .disabled(!controller.canStartStreaming)
        }
    }

    // MARK: - Target Selection Card

    private var targetCard: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("Cíl přenosu")
                .font(.subheadline.weight(.medium))
                .foregroundStyle(.secondary)

            discoveredFrameRow

            Divider()

            VStack(alignment: .leading, spacing: 6) {
                Text("Ruční adresa brýlí")
                    .font(.subheadline)
                    .foregroundStyle(.primary)

                HStack(spacing: 8) {
                    TextField("Zadejte adresu brýlí", text: $controller.manualHost)
                        .textInputAutocapitalization(.never)
                        .autocorrectionDisabled(true)
                        .keyboardType(.URL)
                        .submitLabel(.done)
                        .focused($isHostFieldFocused)
                        .disabled(controller.isRunning)
                        .frame(minHeight: 44)
                        .padding(.horizontal, 12)
                        .background(Color(.tertiarySystemGroupedBackground))
                        .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                        .opacity(controller.isRunning ? 0.6 : 1.0)

                    if !controller.manualHost.isEmpty && !controller.isRunning {
                        Button {
                            controller.clearManualHost()
                        } label: {
                            Image(systemName: "xmark.circle.fill")
                                .font(.title3)
                                .foregroundStyle(.secondary)
                                .frame(minWidth: 44, minHeight: 44)
                        }
                        .accessibilityLabel("Smazat ruční adresu")
                    }
                }

                if controller.isRunning {
                    Text("Pro změnu adresy nejdřív zastavte odesílání.")
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                } else if controller.hasInvalidManualHost {
                    Text("Zadaná adresa nemá platný tvar. Zkontrolujte ji a zkuste to znovu.")
                        .font(.footnote)
                        .foregroundStyle(.red)
                } else {
                    Text("Když adresu vyplníte, použije se místo automatického hledání.")
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                }
            }
        }
        .padding(16)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(cardBackground)
        .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
    }

    @ViewBuilder
    private var discoveredFrameRow: some View {
        HStack(alignment: .center, spacing: 12) {
            VStack(alignment: .leading, spacing: 3) {
                Text("Nalezený Frame")
                    .font(.subheadline)
                    .foregroundStyle(.primary)

                if let first = controller.discoveredFrames.first {
                    Text(
                        controller.isUsingManualHost
                            ? "\(first.name) · přepsáno ruční adresou"
                            : first.name
                    )
                    .font(.footnote)
                    .foregroundStyle(.secondary)
                } else {
                    switch controller.discoveryState {
                    case .searching, .idle:
                        HStack(spacing: 6) {
                            ProgressView()
                                .controlSize(.small)
                            Text("Hledám Frame v místní síti…")
                                .font(.footnote)
                                .foregroundStyle(.secondary)
                        }
                    case .notFound:
                        Text("Frame jsem v síti nenašel. Zadejte jeho adresu ručně.")
                            .font(.footnote)
                            .foregroundStyle(.secondary)
                    case .permissionDenied:
                        Text("Chybí přístup k místní síti.")
                            .font(.footnote)
                            .foregroundStyle(.orange)
                    case .found:
                        Text("Nalezeno")
                            .font(.footnote)
                            .foregroundStyle(.secondary)
                    }
                }
            }

            Spacer(minLength: 8)

            if controller.discoveryState == .notFound && controller.discoveredFrames.isEmpty {
                Button {
                    controller.retryDiscovery()
                } label: {
                    Text("Hledat znovu")
                        .font(.subheadline.weight(.medium))
                        .frame(minHeight: 44)
                }
                .buttonStyle(.bordered)
            }
        }
    }

    // MARK: - Mode and Background Card

    private var modeAndBackgroundCard: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    Text("Běh na pozadí")
                        .font(.subheadline)
                        .foregroundStyle(.primary)
                    Text(backgroundStatusDescription)
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                }
                Spacer(minLength: 8)
                Text(backgroundStatusLabel)
                    .font(.footnote.weight(.medium))
                    .foregroundStyle(backgroundStatusTint)
            }
            .frame(minHeight: 44)

            Divider()

            VStack(alignment: .leading, spacing: 4) {
                Toggle(isOn: $controller.isSynthetic) {
                    Text("Zkušební pohyb")
                        .font(.subheadline)
                        .foregroundStyle(.primary)
                }
                .frame(minHeight: 44)

                Text("Posílá plynulý vymyšlený pohyb místo snímačů telefonu.")
                    .font(.footnote)
                    .foregroundStyle(.secondary)
            }
        }
        .padding(16)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(cardBackground)
        .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
    }

    // MARK: - Technical Details Disclosure ("Podrobnosti")

    private var detailsCard: some View {
        DisclosureGroup(isExpanded: $controller.isDetailsExpanded) {
            VStack(spacing: 10) {
                Divider()
                    .padding(.top, 6)

                DetailRow(
                    label: "Frekvence vzorků",
                    value: StreamStatsTracker.formatHz(controller.stats.sampleRateHz)
                )
                DetailRow(
                    label: "Rychlost paketů",
                    value: StreamStatsTracker.formatPacketsPerSecond(controller.stats.packetRateHz)
                )
                DetailRow(
                    label: "Odezva PONG (telefon)",
                    value: pongDetailValue
                )
                DetailRow(
                    label: "Odeslané pakety (seq)",
                    value: StreamStatsTracker.formatCount(controller.stats.totalPackets)
                )
                DetailRow(
                    label: "Transport",
                    value: "UDP · port \(WireProtocol.defaultPort)"
                )
                DetailRow(
                    label: "Bonjour služba",
                    value: WireProtocol.bonjourServiceType
                )
                DetailRow(
                    label: "Cílová adresa",
                    value: controller.activeTargetDisplayName ?? "—"
                )
                DetailRow(
                    label: "Stav spojení",
                    value: connectionStateLabel
                )
                DetailRow(
                    label: "Zdroj pohybu",
                    value: controller.isSynthetic
                        ? "Syntetický (flags bit0)"
                        : "CoreMotion (xArbitraryCorrectedZVertical)"
                )
                DetailRow(
                    label: "Stav aplikace",
                    value: foregroundStateLabel
                )
                DetailRow(
                    label: "Poloha pro pozadí",
                    value: locationPermissionLabel
                )
            }
            .padding(.top, 4)
        } label: {
            Text("Podrobnosti")
                .font(.subheadline.weight(.medium))
                .foregroundStyle(.primary)
                .frame(minHeight: 44, alignment: .leading)
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 8)
        .background(cardBackground)
        .clipShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
    }

    // MARK: - Helpers

    private var cardBackground: Color {
        Color(.secondarySystemGroupedBackground)
    }

    private var backgroundStatusLabel: String {
        if controller.locationPermission.isDeniedOrRestricted {
            return "Chybí poloha"
        }
        if controller.isRunning && controller.isBackgroundKeepAliveActive {
            return controller.foregroundState == .background ? "Běží na pozadí" : "Aktivní"
        }
        if controller.isRunning {
            return "Čeká na povolení"
        }
        return "Vypnutý"
    }

    private var backgroundStatusDescription: String {
        if controller.locationPermission.isDeniedOrRestricted {
            return "Po přepnutí aplikace se přenos pozastaví."
        }
        if controller.isRunning && controller.isBackgroundKeepAliveActive {
            return "Přenos zůstane zapnutý i po přepnutí do jiné aplikace."
        }
        return "Zapne se automaticky při spuštění odesílání."
    }

    private var backgroundStatusTint: Color {
        if controller.locationPermission.isDeniedOrRestricted {
            return .orange
        }
        if controller.isRunning && controller.isBackgroundKeepAliveActive {
            return .green
        }
        return .secondary
    }

    private var pongDetailValue: String {
        guard let turnaround = controller.stats.lastPongTurnaroundMs else {
            return controller.isRunning ? "Čeká na PING" : "—"
        }
        let ms = StreamStatsTracker.formatMilliseconds(turnaround)
        if let age = controller.stats.secondsSinceLastPong {
            return "\(ms) (před \(StreamStatsTracker.formatSeconds(age)))"
        }
        return ms
    }

    private var connectionStateLabel: String {
        switch controller.connectionState {
        case .stopped: return "Odpojeno"
        case .connecting: return "Připojuje se"
        case .ready: return "Připojeno"
        case .waiting: return "Čeká na síť"
        case .permissionDenied: return "Odepřeno"
        case .failed: return "Chyba spojení"
        }
    }

    private var foregroundStateLabel: String {
        switch controller.foregroundState {
        case .foreground: return "V popředí"
        case .inactive: return "Neaktivní"
        case .background: return "Na pozadí"
        }
    }

    private var locationPermissionLabel: String {
        switch controller.locationPermission {
        case .notDetermined: return "Zatím nepožádáno"
        case .authorizedWhenInUse: return "Povoleno při používání"
        case .authorizedAlways: return "Povoleno vždy"
        case .denied: return "Odepřeno"
        case .restricted: return "Omezeno"
        }
    }

    private func handleHeroSecondaryAction(_ kind: StatusHeroModel.SecondaryActionKind?) {
        switch kind {
        case .openSettings:
            controller.openSystemSettings()
        case .retryDiscovery:
            controller.retryDiscovery()
        case .enableSynthetic:
            controller.isSynthetic = true
        case nil:
            break
        }
    }
}

// MARK: - Supporting Views and Presentation Model

private struct StatusHeroModel {
    enum SecondaryActionKind {
        case openSettings
        case retryDiscovery
        case enableSynthetic
    }

    let badgeText: String
    let badgeIcon: String
    let tint: Color
    let showsSpinner: Bool
    let showsSyntheticBadge: Bool
    let heroMetric: String?
    let title: String
    let subtitle: String
    let secondaryActionTitle: String?
    let secondaryActionKind: SecondaryActionKind?

    static func make(from status: ScreenStatus) -> StatusHeroModel {
        switch status {
        case .permissionDeniedLocalNetwork:
            return StatusHeroModel(
                badgeText: "Chybí oprávnění",
                badgeIcon: "wifi.exclamationmark",
                tint: .red,
                showsSpinner: false,
                showsSyntheticBadge: false,
                heroMetric: nil,
                title: "Aplikace nemá přístup k místní síti",
                subtitle: "Aplikace nemá přístup k místní síti. Povolte ho v Nastavení → Soukromí → Místní síť.",
                secondaryActionTitle: "Otevřít Nastavení",
                secondaryActionKind: .openSettings
            )
        case .permissionDeniedMotion:
            return StatusHeroModel(
                badgeText: "Chybí oprávnění",
                badgeIcon: "gyroscope",
                tint: .red,
                showsSpinner: false,
                showsSyntheticBadge: false,
                heroMetric: nil,
                title: "Aplikace nemá přístup ke snímačům pohybu",
                subtitle: "Aplikace nemá přístup ke snímačům pohybu. Povolte ho v Nastavení → Soukromí → Pohyb a kondice.",
                secondaryActionTitle: "Otevřít Nastavení",
                secondaryActionKind: .openSettings
            )
        case .motionUnavailableOnDevice:
            return StatusHeroModel(
                badgeText: "Snímače nedostupné",
                badgeIcon: "sensor.tag.radiowaves.forward.fill",
                tint: .orange,
                showsSpinner: false,
                showsSyntheticBadge: false,
                heroMetric: nil,
                title: "Zařízení nemá snímače pohybu",
                subtitle: "Pro vyzkoušení na simulátoru zapněte Zkušební pohyb.",
                secondaryActionTitle: "Zapnout zkušební pohyb",
                secondaryActionKind: .enableSynthetic
            )
        case .invalidManualAddress:
            return StatusHeroModel(
                badgeText: "Neplatná adresa",
                badgeIcon: "exclamationmark.triangle.fill",
                tint: .orange,
                showsSpinner: false,
                showsSyntheticBadge: false,
                heroMetric: nil,
                title: "Zadaná adresa nemá platný tvar",
                subtitle: "Opravte ruční adresu brýlí níže, nebo ji smažte pro automatické hledání.",
                secondaryActionTitle: nil,
                secondaryActionKind: nil
            )
        case .searching:
            return StatusHeroModel(
                badgeText: "Hledám Frame",
                badgeIcon: "magnifyingglass",
                tint: .blue,
                showsSpinner: true,
                showsSyntheticBadge: false,
                heroMetric: nil,
                title: "Hledám Frame v místní síti…",
                subtitle: "Ujistěte se, že jsou brýle zapnuté na stejné Wi-Fi, nebo zadejte jejich adresu níže.",
                secondaryActionTitle: nil,
                secondaryActionKind: nil
            )
        case .notFound:
            return StatusHeroModel(
                badgeText: "Nenalezeno",
                badgeIcon: "magnifyingglass.circle",
                tint: .orange,
                showsSpinner: false,
                showsSyntheticBadge: false,
                heroMetric: nil,
                title: "Frame jsem v síti nenašel",
                subtitle: "Frame jsem v síti nenašel. Zadejte jeho adresu ručně.",
                secondaryActionTitle: "Hledat znovu",
                secondaryActionKind: .retryDiscovery
            )
        case .readyToSend(let targetLabel, let isSynthetic):
            return StatusHeroModel(
                badgeText: "Připraveno",
                badgeIcon: "checkmark.circle.fill",
                tint: .secondary,
                showsSpinner: false,
                showsSyntheticBadge: isSynthetic,
                heroMetric: nil,
                title: "Odesílání je zastavené",
                subtitle: "Připraveno odesílat pohyb do „\(targetLabel)“.",
                secondaryActionTitle: nil,
                secondaryActionKind: nil
            )
        case .sending(let rateHz, let targetLabel, let isSynthetic):
            return StatusHeroModel(
                badgeText: "Odesílá",
                badgeIcon: "dot.radiowaves.left.and.right",
                tint: .green,
                showsSpinner: false,
                showsSyntheticBadge: isSynthetic,
                heroMetric: StreamStatsTracker.formatHumanRate(rateHz),
                title: "Pohyb se odesílá",
                subtitle: "Cíl: \(targetLabel). Displej zůstane zapnutý, dokud je aplikace v popředí.",
                secondaryActionTitle: nil,
                secondaryActionKind: nil
            )
        case .sendingInBackground(let rateHz, let targetLabel, let isSynthetic):
            return StatusHeroModel(
                badgeText: "Odesílá na pozadí",
                badgeIcon: "moon.stars.fill",
                tint: .indigo,
                showsSpinner: false,
                showsSyntheticBadge: isSynthetic,
                heroMetric: StreamStatsTracker.formatHumanRate(rateHz),
                title: "Odesílání běží na pozadí",
                subtitle: "Cíl: \(targetLabel). Můžete používat jiné aplikace.",
                secondaryActionTitle: nil,
                secondaryActionKind: nil
            )
        case .frameUnresponsive(let rateHz, let targetLabel, let isSynthetic):
            return StatusHeroModel(
                badgeText: "Frame neodpovídá",
                badgeIcon: "exclamationmark.triangle.fill",
                tint: .orange,
                showsSpinner: false,
                showsSyntheticBadge: isSynthetic,
                heroMetric: StreamStatsTracker.formatHumanRate(rateHz),
                title: "Frame neodpovídá",
                subtitle: "Brýle na adrese \(targetLabel) neodpověděly déle než 2 sekundy. Zkontrolujte příjem na brýlích a Wi-Fi.",
                secondaryActionTitle: nil,
                secondaryActionKind: nil
            )
        }
    }
}

private struct StatusPill: View {
    let title: String
    let systemImage: String
    let tint: Color
    let showsSpinner: Bool

    var body: some View {
        HStack(spacing: 6) {
            if showsSpinner {
                ProgressView()
                    .controlSize(.mini)
                    .tint(tint)
            } else {
                Image(systemName: systemImage)
                    .font(.caption.weight(.semibold))
            }
            Text(title)
                .font(.caption.weight(.semibold))
        }
        .foregroundStyle(tint)
        .padding(.horizontal, 10)
        .padding(.vertical, 6)
        .background(tint.opacity(0.14))
        .clipShape(Capsule())
    }
}

private struct DetailRow: View {
    let label: String
    let value: String

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: 12) {
            Text(label)
                .font(.footnote)
                .foregroundStyle(.secondary)
            Spacer(minLength: 8)
            Text(value)
                .font(.footnote.monospacedDigit())
                .foregroundStyle(.primary)
                .multilineTextAlignment(.trailing)
        }
    }
}
