import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

ScrollView {
    id: view
    implicitWidth: 350
    implicitHeight: 710
    contentWidth: availableWidth
    clip: true
    background: Rectangle { color: "#f5f7f5" }

    readonly property var sample: _FlightPanel.telemetry
    readonly property var phases: ({
        takeoff: "Вертикальный взлёт",
        acceleration: "Переход к маршевому полёту",
        cruise: "Маршевый полёт",
        approach: "Торможение перед посадкой",
        landing: "Вертикальная посадка",
        landed: "На площадке"
    })

    function number(value, digits, unit) {
        if (value === undefined || value === null)
            return "—"
        const factor = Math.pow(10, digits)
        const rounded = Math.round(Number(value) * factor) / factor + 0
        return rounded.toLocaleString(Qt.locale("ru_RU"), "f", digits) + unit
    }

    function measurement(field) {
        const value = view.sample[field[1]]
        if (field[1] === "gnss_available")
            return value === true ? "Есть отметка" : value === false ? "Нет отметки" : "—"
        if (value === undefined || value === null)
            return "—"
        if (field[1] === "heading_deg")
            return number(Math.round(value * 10) % 3600 / 10, 1, "°")
        return number(value * (field[4] || 1), field[2], field[3])
    }

    component PanelButton: Button {
        id: action
        contentItem: Label {
            text: action.text
            font: action.font
            color: action.highlighted ? "white" : "#1d2927"
            horizontalAlignment: Text.AlignHCenter
            verticalAlignment: Text.AlignVCenter
            opacity: action.enabled ? 1 : .55
        }
    }

    ColumnLayout {
        width: view.availableWidth
        spacing: 9

        Label {
            Layout.fillWidth: true
            Layout.leftMargin: 12
            Layout.rightMargin: 12
            text: view.phases[view.sample.phase] || "Полёт"
            font.bold: true
            font.pixelSize: 17
            wrapMode: Text.Wrap
        }

        RowLayout {
            Layout.fillWidth: true
            Layout.leftMargin: 12
            Layout.rightMargin: 12
            PanelButton {
                text: _FlightPanel.playing ? "Пауза" : "Пуск"
                highlighted: true
                enabled: _FlightPanel.ready
                onClicked: _FlightPanel.togglePlay()
            }
            PanelButton {
                text: "С начала"
                enabled: _FlightPanel.ready
                onClicked: _FlightPanel.restart()
            }
            PanelButton {
                text: "Следить"
                enabled: _FlightPanel.ready
                onClicked: _FlightPanel.follow()
            }
        }

        Slider {
            Layout.fillWidth: true
            Layout.leftMargin: 12
            Layout.rightMargin: 12
            Accessible.name: "Положение в записи полёта"
            from: 0
            to: Math.max(_FlightPanel.duration, 0.001)
            value: _FlightPanel.time
            enabled: _FlightPanel.duration > 0
            onMoved: _FlightPanel.seek(value)
        }
        RowLayout {
            Layout.fillWidth: true
            Layout.leftMargin: 12
            Layout.rightMargin: 12
            ComboBox {
                Accessible.name: "Ветровой режим"
                model: ["С ветром", "Штиль"]
                currentIndex: _FlightPanel.mode === "calm" ? 1 : 0
                onActivated: _FlightPanel.setMode(index === 1 ? "calm" : "wind")
            }
            Label {
                Layout.fillWidth: true
                horizontalAlignment: Text.AlignRight
                text: view.number(_FlightPanel.time, 1, "") + " / " +
                      view.number(_FlightPanel.duration, 0, " с")
            }
        }

        Label {
            Layout.fillWidth: true
            Layout.leftMargin: 12
            Layout.rightMargin: 12
            visible: text.length > 0
            wrapMode: Text.Wrap
            text: _FlightPanel.error || (_FlightPanel.ready && _FlightPanel.time >= _FlightPanel.duration
                                        ? _FlightPanel.status : "")
        }

        Repeater {
            model: [
                { title: "Топливо", fields: [
                    ["Остаток", "fuel_remaining_l", 1, " мл", 1000],
                    ["Расход за полёт", "fuel_used_l", 2, " мл", 1000],
                    ["Расход сейчас", "fuel_rate_l_h", 3, " л/ч"],
                    ["Посадочный резерв · 5%", "landing_reserve_l", 1, " мл", 1000],
                    ["Израсходовано на заходе", "approach_fuel_used_l", 2, " мл", 1000]
                ] },
                { title: "Электроэнергия", fields: [
                    ["Остаток батареи", "battery_wh", 2, " Вт·ч"],
                    ["Израсходовано", "electric_used_wh", 3, " Вт·ч"],
                    ["Приборы и процессор", "power_w", 1, " Вт"]
                ] },
                { title: "Параметры полёта", fields: [
                    ["Высота над рельефом", "agl_m", 1, " м"],
                    ["Ультразвук под корпусом", "ultrasound_m", 2, " м"],
                    ["Путевая скорость", "speed_m_s", 1, " м/с"],
                    ["Вертикальная скорость", "climb_m_s", 1, " м/с"],
                    ["Курс корпуса", "heading_deg", 1, "°"],
                    ["Тангаж", "pitch_deg", 1, "°"],
                    ["Крен", "roll_deg", 1, "°"],
                    ["Боковой ветер · восток", "wind_m_s", 1, " м/с"],
                    ["GNSS", "gnss_available"],
                    ["Ошибка оценки ИНС", "ins_error_m", 2, " м"]
                ] }
            ]
            delegate: GroupBox {
                required property var modelData
                Layout.fillWidth: true
                Layout.leftMargin: 12
                Layout.rightMargin: 12
                title: modelData.title
                ColumnLayout {
                    anchors.fill: parent
                    Repeater {
                        model: modelData.fields
                        delegate: RowLayout {
                            required property var modelData
                            Layout.fillWidth: true
                            Label {
                                Layout.fillWidth: true
                                text: modelData[0]
                                wrapMode: Text.Wrap
                            }
                            Label {
                                text: view.measurement(modelData)
                                font.bold: true
                            }
                        }
                    }
                }
            }
        }
        Item { Layout.preferredHeight: 8 }
    }
}
