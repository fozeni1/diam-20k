import QtQuick 2.15
import QtQuick.Controls 2.15
import QtQuick.Layouts 1.15

ScrollView {
    id: view
    readonly property var controller: typeof _FlightPanel !== "undefined" ? _FlightPanel : FlightPanel
    implicitWidth: 350
    implicitHeight: 710
    contentWidth: availableWidth
    clip: true
    background: Rectangle { color: "#f5f7f5" }

    readonly property var sample: view.controller.telemetry
    readonly property var phases: ({
        takeoff: "Вертикальный взлёт",
        acceleration: "Переход к маршевому полёту",
        cruise: "Маршевый полёт",
        approach: "Торможение перед посадкой",
        landing: "Вертикальная посадка",
        landed: "На площадке"
    })

    function vectorCharts(key, unit) {
        return ["X", "Y", "Z"].map(function(axis, i) { return ["Ось " + axis, key, unit, i] })
    }
    readonly property var chartGroups: [
        [["Высота над землёй","agl_m","м"], ["Остаток топлива","fuel_remaining_l","л"],
         ["Воздух · расчёт","air_temperature_c","°C"], ["Расход","fuel_rate_l_h","л/ч"],
         ["Скорость","speed_m_s","м/с"], ["Ветер","wind_m_s","м/с"]],
        [["Барометр","baro_pa","Па"], ["Скоростной напор","dynamic_pressure_pa","Па"],
         ["Дальномер","range_down_m","м"], ["Ультразвук","ultrasound_m","м"],
         ["Высота GNSS","gnss_deg_deg_m","м",2], ["Ошибка ИНС","ins_error_m","м"]],
        vectorCharts("gyro_rad_s","рад/с"), vectorCharts("accel_m_s2","м/с²"), vectorCharts("mag_ut","мкТл")
    ]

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

    component TaskInput: RowLayout {
        id: field
        property int minimum: 0
        property int maximum: 40
        property int initial: 0
        property string key
        readonly property real value: Number(editor.text)
        readonly property bool valid: /^-?[0-9]+$/.test(editor.text) && value >= minimum && value <= maximum
        Layout.fillWidth: true
        enabled: !view.controller.busy
        spacing: 6
        PanelButton {
            text: "−"
            objectName: field.key + "Less"
            Layout.preferredWidth: 48
            enabled: field.valid && field.value > field.minimum
            onClicked: editor.text = String(field.value - 1)
        }
        TextField {
            id: editor
            objectName: field.key
            text: String(field.initial)
            Layout.fillWidth: true
            horizontalAlignment: TextInput.AlignHCenter
            inputMethodHints: Qt.ImhFormattedNumbersOnly
            selectByMouse: true
            color: field.valid ? "#143c34" : "#b33a10"
            onPressed: function(event) { selectAll() }
            onActiveFocusChanged: if (activeFocus) selectAll()
            onAccepted: focus = false
        }
        PanelButton {
            text: "+"
            objectName: field.key + "More"
            Layout.preferredWidth: 48
            enabled: field.valid && field.value < field.maximum
            onClicked: editor.text = String(field.value + 1)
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
                text: view.controller.playing ? "Пауза" : "Пуск"
                highlighted: true
                enabled: view.controller.ready
                onClicked: view.controller.togglePlay()
            }
            PanelButton {
                text: "С начала"
                enabled: view.controller.ready && !view.controller.busy
                onClicked: view.controller.restart()
            }
            PanelButton {
                text: "Следить"
                enabled: view.controller.ready && !view.controller.busy
                onClicked: view.controller.follow()
            }
        }

        Slider {
            Layout.fillWidth: true
            Layout.leftMargin: 12
            Layout.rightMargin: 12
            Accessible.name: "Положение в записи полёта"
            from: 0
            to: Math.max(view.controller.duration, 0.001)
            value: view.controller.time
            enabled: !view.controller.busy && view.controller.duration > 0
            onMoved: view.controller.seek(value)
        }
        RowLayout {
            Layout.fillWidth: true
            Layout.leftMargin: 12
            Layout.rightMargin: 12
            ComboBox {
                enabled: !view.controller.busy
                Accessible.name: "Ветровой режим"
                model: ["С ветром", "Штиль"]
                currentIndex: view.controller.mode === "calm" ? 1 : 0
                onActivated: view.controller.setMode(index === 1 ? "calm" : "wind")
            }
            Label {
                Layout.fillWidth: true
                horizontalAlignment: Text.AlignRight
                text: view.number(view.controller.time, 1, "") + " / " +
                      view.number(view.controller.duration, 0, " с")
            }
        }

        Label {
            Layout.fillWidth: true
            Layout.leftMargin: 12
            Layout.rightMargin: 12
            visible: text.length > 0
            wrapMode: Text.Wrap
            text: view.controller.error || (view.controller.ready && view.controller.time >= view.controller.duration
                                        ? view.controller.status : "")
        }

        TabBar {
            id: tabs
            Layout.fillWidth: true
            TabButton { text: "Графики" }
            TabButton { objectName: "taskTab"; text: "Задание" }
            TabButton { text: "Приборы" }
        }

        ComboBox {
            id: group
            visible: tabs.currentIndex === 0
            Layout.fillWidth: true
            Layout.leftMargin: 12
            Layout.rightMargin: 12
            model: ["Полёт и топливо", "Датчики и навигация", "Гироскоп · рад/с", "Акселерометр · м/с²", "Магнитометр · мкТл"]
        }
        Repeater {
            model: tabs.currentIndex === 0 ? view.chartGroups[group.currentIndex] : []
            delegate: Rectangle {
                id: card
                required property var modelData
                Layout.fillWidth: true
                Layout.leftMargin: 12
                Layout.rightMargin: 12
                implicitHeight: 155
                color: "white"
                border.color: "#d3deda"
                radius: 7
                readonly property int axis: modelData.length > 3 ? modelData[3] : -1
                readonly property var currentValue: {
                    var value = view.sample[modelData[1]]
                    if (value === undefined && view.sample.sensors)
                        value = view.sample.sensors[modelData[1]]
                    return axis < 0 || !value ? value : value[axis]
                }
                readonly property var points: {
                    if (!view.controller.revision) return []
                    return view.controller.series(modelData[1], axis)
                }
                onPointsChanged: graph.requestPaint()
                Label {
                    x: 10; y: 9
                    text: card.modelData[0]
                    color: "#183a37"; font.bold: true
                }
                Label {
                    anchors.right: parent.right; anchors.rightMargin: 10; y: 9
                    text: view.number(card.currentValue, 3, " " + card.modelData[2])
                    color: "#00685d"; font.bold: true
                }
                Canvas {
                    id: graph
                    x: 10; y: 35; width: parent.width - 20; height: 92
                    property string limits: ""
                    onPaint: {
                        var ctx = getContext("2d")
                        ctx.clearRect(0,0,width,height)
                        var values = card.points, low = Infinity, high = -Infinity
                        for (var i=0; i<values.length; ++i) {
                            if (typeof values[i] !== "number") continue
                            low = Math.min(low,values[i])
                            high = Math.max(high,values[i])
                        }
                        if (!isFinite(low)) { limits = "Нет данных"; return }
                        limits = view.number(low,3,"") + " … " + view.number(high,3,"")
                        ctx.strokeStyle = "#e0e9e6"
                        ctx.lineWidth = 1
                        ctx.beginPath()
                        for (var k=1; k<4; ++k) {
                            ctx.moveTo(width*k/4,0); ctx.lineTo(width*k/4,height)
                            ctx.moveTo(0,height*k/4); ctx.lineTo(width,height*k/4)
                        }
                        ctx.stroke()
                        ctx.beginPath()
                        var active = false
                        for (var j=0; j<values.length; ++j) {
                            var v = values[j]
                            if (typeof v !== "number") { active=false; continue }
                            var px = width*j/Math.max(1,values.length-1)
                            var py = high === low ? height/2 : 4+(height-8)*(high-v)/(high-low)
                            if (active) ctx.lineTo(px,py)
                            else { ctx.moveTo(px,py); ctx.lineTo(px+0.5,py) }
                            active = true
                        }
                        ctx.lineWidth = 1.6
                        ctx.strokeStyle = "#007969"
                        ctx.stroke()
                    }
                    Rectangle {
                        width: 2; height: parent.height; color: "#da6a32"
                        x: (parent.width-width)*view.controller.time/Math.max(0.001,view.controller.duration)
                    }
                    MouseArea {
                        anchors.fill: parent
                        onClicked: function(mouse) { view.controller.seek(mouse.x/width*view.controller.duration) }
                    }
                }
                Label { x: 10; y: 131; text: "0 с"; color: "#496660" }
                Label { anchors.horizontalCenter: parent.horizontalCenter; y: 131; text: graph.limits; font.pixelSize: 12 }
                Label { anchors.right: parent.right; anchors.rightMargin: 10; y: 131; text: view.number(view.controller.duration,0," с") }
            }
        }

        ColumnLayout {
            visible: tabs.currentIndex === 1
            Layout.fillWidth: true
            Layout.margins: 12
            spacing: 6

            Label {
                Layout.fillWidth: true
                font.bold: true
                color: "#005746"
                text: "Над землёй   " + view.number(view.sample.agl_m, 1, " м")
                      + "    ·    " + view.number(view.sample.climb_m_s, 1, " м/с")
            }
            Label {
                Layout.fillWidth: true
                text: "От исходного пути     ↑ " + view.number(view.sample.upOffset, 2, " м")
                      + "    → " + view.number(view.sample.eastOffset, 2, " м")
                font.pixelSize: 13
            }
            Label {
                Layout.fillWidth: true
                wrapMode: Text.Wrap
                color: "#005746"
                text: {
                    var s = view.sample, t = view.controller.time
                    if (!s.hasRouteChange) return "Высота задаётся как прибавка к маршруту. В середине манёвра — максимум, затем возврат."
                    var hint = "Жёлтый пунктир — исходный путь."
                    if (s.taskStart === undefined) return "Возврат завершён. " + hint
                    var prefix = view.controller.playing ? "" : "Пауза. Нажмите «Пуск». "
                    if (t < s.taskStart)
                        return prefix + "До начала " + view.number(s.taskStart-t,1," с. ") + hint
                    if (t < s.taskPeak)
                        return prefix + "До максимума " + view.number(s.taskPeak-t,1," с. ") + hint
                    return prefix + "До возврата " + view.number(s.taskEnd-t,1," с. ") + hint
                }
            }

            Label { text: "Подъём от маршрута, 0…40 м" }
            TaskInput { id: up; key: "taskUp"; initial: 10 }
            Label { text: "Запад (−) / восток (+), −80…80 м" }
            TaskInput { id: east; key: "taskEast"; minimum: -80; maximum: 80 }
            Label { text: "Время с возвратом, 20…90 с" }
            TaskInput { id: lengthBox; key: "taskDuration"; minimum: 20; maximum: 90; initial: 40 }
            PanelButton {
                objectName: "applyTask"
                text: view.controller.busy ? "Проверка маршрута…" : "Изменить маршрут"
                Layout.fillWidth: true
                highlighted: true
                enabled: !view.controller.busy && view.sample.phase === "cruise"
                         && up.valid && east.valid && lengthBox.valid
                onClicked: {
                    forceActiveFocus()
                    view.controller.changeTask(up.value, east.value, lengthBox.value)
                }
            }
            Label {
                Layout.fillWidth: true
                wrapMode: Text.Wrap
                text: !(up.valid && east.valid && lengthBox.valid) ?
                      "Укажите целые числа в пределах, указанных над полями." :
                      view.controller.taskInfo || (view.sample.phase === "cruise" ?
                      "В движении — через 7 с. На паузе — с выбранного кадра." : "Доступно с 18-й секунды до торможения.")
            }
        }

        Repeater {
            model: tabs.currentIndex !== 2 ? [] : [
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
