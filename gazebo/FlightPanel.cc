#include "FlightPanel.hh"

#include <algorithm>
#include <cmath>

#include <QDir>
#include <QFile>
#include <QJsonDocument>
#include <QJsonObject>
#include <QQuaternion>
#include <QtConcurrent/QtConcurrentRun>
#include <gz/msgs/boolean.pb.h>
#include <gz/msgs/pose.pb.h>
#include <gz/plugin/Register.hh>

static QJsonObject readRecording(const QString &folder)
{
  QFile file(QDir(folder).filePath("flight.json"));
  if (!file.open(QIODevice::ReadOnly))
    return {};
  return QJsonDocument::fromJson(file.readAll()).object();
}

FlightPanel::FlightPanel()
    : trackPublisher(node.Advertise<gz::msgs::CameraTrack>("/gui/track"))
{
  connect(&worker, &QProcess::errorOccurred, this, [this](QProcess::ProcessError cause) {
    if (cause == QProcess::FailedToStart) {
      updating = false;
      taskInfo = worker.errorString();
      emit changed();
    }
  });
  connect(&worker, qOverload<int, QProcess::ExitStatus>(&QProcess::finished),
          this, [this](int code, QProcess::ExitStatus exitStatus) {
    if (code != 0 || exitStatus != QProcess::NormalExit) {
      updating = false;
      taskInfo = QStringLiteral("Задание отклонено. ") + QString::fromUtf8(worker.readAllStandardError()).trimmed().right(280);
      emit changed();
      return;
    }
    pendingFolder = QString::fromUtf8(worker.readAllStandardOutput()).trimmed();
    reader.setFuture(QtConcurrent::run(readRecording, pendingFolder));
  });
  connect(&reader, &QFutureWatcher<QJsonObject>::finished, this, [this] {
    updating = false;
    const double now = Playing() ? startTime + clock.elapsed() / 1000.0 : seconds;
    if (now > switchTime) {
      taskInfo = QStringLiteral("Расчёт опоздал. Полёт продолжается по прежнему заданию.");
    } else if (installRecording(pendingFolder, reader.result())) {
      render(now);
      return;
    }
    emit changed();
  });
  timer.setTimerType(Qt::PreciseTimer);
  timer.setInterval(33);
  connect(&timer, &QTimer::timeout, this, [this] {
    const double next = std::min(duration, startTime + clock.elapsed() / 1000.0);
    if (next >= duration)
      timer.stop();
    render(next);
  });
}

void FlightPanel::LoadConfig(const tinyxml2::XMLElement *element)
{
  const auto *dir = element ? element->FirstChildElement("replay_dir") : nullptr;
  if (!dir || !dir->GetText())
  {
    error = QStringLiteral("Укажите папку записей полёта");
    emit changed();
    return;
  }
  replayDir = QString::fromUtf8(dir->GetText());
  setMode("wind");
  QTimer::singleShot(2400, this, &FlightPanel::follow);
}

void FlightPanel::setMode(const QString &choice)
{
  if (updating || (choice != "wind" && choice != "calm"))
    return;
  timer.stop();
  const auto folder = QDir(replayDir).filePath(choice);
  if (installRecording(folder, readRecording(folder))) {
    mode = choice;
    restart();
  }
}

bool FlightPanel::installRecording(const QString &folder, const QJsonObject &data)
{
  const auto recorded = data.value("frames").toArray();
  const auto values = data.value("telemetry").toArray();
  if (recorded.isEmpty() || values.size() != recorded.size() ||
      (!data.value("maneuvers").toArray().isEmpty() && recorded.size() != originalFrames.size()))
  {
    error = QStringLiteral("Не удалось загрузить запись и телеметрию: ") + folder;
    emit changed();
    return false;
  }
  currentFolder = folder;
  cruiseEnd = lastManeuverEnd = 0;
  for (const auto &phase : data.value("phases").toArray()) {
    if (phase.toObject()["name"].toString() == "approach")
      cruiseEnd = phase.toObject()["time_s"].toDouble();
  }
  taskInfo.clear();
  maneuvers = data.value("maneuvers").toArray();
  if (maneuvers.isEmpty()) {
    originalFrames = recorded;
  } else {
    const auto item = maneuvers.last().toObject();
    lastManeuverEnd = item["start_s"].toDouble() + item["duration_s"].toDouble();
  }
  ++revision;
  frames = recorded;
  measurements = values;
  // Recordings made before the propeller model was added simply have no such block.
  const auto propeller = data.value("propeller").toObject();
  const auto offset = propeller.value("offset_m").toArray();
  propellerAngles = propeller.value("angle_rad").toArray();
  if (offset.size() == 3 && propellerAngles.size() == frames.size())
    propellerOffset = QVector3D(offset.at(0).toDouble(), offset.at(1).toDouble(), offset.at(2).toDouble());
  else
    propellerAngles = QJsonArray();
  duration = frames.last().toArray().at(0).toDouble();
  status = data.value("status").toString();
  error.clear();
  emit recordingChanged();
  return true;
}

void FlightPanel::changeTask(double up, double east, double durationSeconds)
{
  if (updating || telemetry.value("phase").toString() != "cruise")
    return;
  if (up == 0. && east == 0.) {
    taskInfo = QStringLiteral("Укажите подъём или боковое смещение.");
    emit changed();
    return;
  }
  // Выбираем будущий кадр. До него у обеих записей общие положение и приборы.
  switchTime = std::ceil((seconds + (Playing() ? 7. : 0.)) * 20.) / 20.;
  if (switchTime + durationSeconds > cruiseEnd || switchTime < lastManeuverEnd) {
    taskInfo = QStringLiteral("Нужен свободный интервал до торможения. Измените длительность или время подачи.");
    emit changed();
    return;
  }
  updating = true;
  taskInfo = QStringLiteral("Проверяем маршрут. Начало манёвра в %1 с.").arg(switchTime, 0, 'f', 2);
  emit changed();
  worker.setWorkingDirectory(qEnvironmentVariable("DIAM_PROJECT"));
  worker.start(qEnvironmentVariable("DIAM_PYTHON"), QStringList{
    "-m", "diam20k.flight_control", "--revise", currentFolder, "--task",
    QString::number(switchTime, 'f', 6), QString::number(durationSeconds),
    QString::number(east), QString::number(up)});
}

QVariantList FlightPanel::series(const QString &key, int axis) const
{
  QVariantList result;
  result.reserve(measurements.size());
  for (const auto &row : measurements) {
    const auto sample = row.toObject();
    auto value = sample.value(key);
    if (value.isUndefined())
      value = sample.value("sensors").toObject().value(key);
    if (axis >= 0)
      value = value.toArray().at(axis);
    result.append(value.isDouble() ? value.toVariant() : QVariant());
  }
  return result;
}

void FlightPanel::togglePlay()
{
  if (!Ready())
    return;
  if (Playing())
  {
    timer.stop();
    emit changed();
    return;
  }
  if (seconds >= duration)
    restart();
  if (duration > 0)
  {
    startTime = seconds;
    clock.restart();
    timer.start();
  }
  emit changed();
}

void FlightPanel::restart()
{
  seek(0);
}

void FlightPanel::seek(double time)
{
  if (updating || !Ready() || !std::isfinite(time))
    return;
  timer.stop();
  render(std::clamp(time, 0., duration));
}

void FlightPanel::follow()
{
  gz::msgs::CameraTrack request;
  request.set_track_mode(gz::msgs::CameraTrack::FOLLOW);
  request.mutable_follow_target()->set_name("diam20k_aircraft");
  request.mutable_follow_offset()->set_x(-14);
  request.mutable_follow_offset()->set_y(-10);
  request.mutable_follow_offset()->set_z(6);
  request.set_follow_pgain(.1);
  request.set_track_pgain(.15);
  trackPublisher.Publish(request);
}

void FlightPanel::render(double time)
{
  seconds = time;
  // Find the last recorded frame at or before this playback time.
  int low = 0, high = frames.size() - 1;
  while (low < high)
  {
    const int mid = (low + high + 1) / 2;
    if (frames.at(mid).toArray().at(0).toDouble() <= time)
      low = mid;
    else
      high = mid - 1;
  }
  const auto a = frames.at(low).toArray();
  const auto b = frames.at(std::min(low + 1, int(frames.size()) - 1)).toArray();
  const double t0 = a.at(0).toDouble(), t1 = b.at(0).toDouble();
  const double u = t1 > t0 ? (time - t0) / (t1 - t0) : 0.;
  const auto position = [&](int i) { return (1 - u)*a.at(i).toDouble() + u*b.at(i).toDouble(); };
  const auto quaternion = [](const QJsonArray &row) {
    return QQuaternion(row.at(7).toDouble(), row.at(4).toDouble(),
                       row.at(5).toDouble(), row.at(6).toDouble()).normalized();
  };
  const auto q = QQuaternion::slerp(quaternion(a), quaternion(b), u);
  const QVector3D center(position(1), position(2), position(3));
  std::function<void(const gz::msgs::Boolean &, bool)> callback =
      [](const gz::msgs::Boolean &, bool) {};
  const auto place = [&](const char *name, const QVector3D &point, const QQuaternion &turn) {
    gz::msgs::Pose pose;
    pose.set_name(name);
    pose.mutable_position()->set_x(point.x());
    pose.mutable_position()->set_y(point.y());
    pose.mutable_position()->set_z(point.z());
    pose.mutable_orientation()->set_x(turn.x());
    pose.mutable_orientation()->set_y(turn.y());
    pose.mutable_orientation()->set_z(turn.z());
    pose.mutable_orientation()->set_w(turn.scalar());
    return node.Request("/world/diam20k/set_pose", pose, callback);
  };
  bool accepted = place("diam20k_aircraft", center, q);
  if (accepted && !propellerAngles.isEmpty())
  {
    // The propeller follows the tail and turns about the body x axis while the engine runs.
    const double angle = (1 - u)*propellerAngles.at(low).toDouble()
        + u*propellerAngles.at(std::min(low + 1, int(frames.size()) - 1)).toDouble();
    const auto spin = QQuaternion::fromAxisAndAngle(1, 0, 0, float(angle * 180.0 / M_PI));
    accepted = place("diam20k_propeller", center + q.rotatedVector(propellerOffset), q * spin);
  }
  // У исходного пути нет коллизий. Показываем только линию выбранного ветрового режима.
  const QString track = maneuvers.isEmpty() ? QString() : "diam20k_reference_" + mode;
  if (track != visibleTrack) {
    if (!visibleTrack.isEmpty() && place(visibleTrack.toUtf8().constData(), {0, 0, -1000}, {}))
      visibleTrack.clear();
    if (visibleTrack.isEmpty() && !track.isEmpty() && place(track.toUtf8().constData(), {}, {}))
      visibleTrack = track;
  }

  if (!accepted)
  {
    timer.stop();
    error = QStringLiteral("Gazebo не принял команду положения");
  }
  else
    error.clear();
  telemetry = measurements.at(low).toObject().toVariantMap();
  // Сравниваем два рассчитанных положения в один момент, включая возврат и перемотку.
  const auto before = originalFrames.at(low).toArray();
  const auto after = originalFrames.at(std::min(low + 1, int(originalFrames.size()) - 1)).toArray();
  const auto offset = [&](int i) {
    return position(i) - ((1 - u)*before.at(i).toDouble() + u*after.at(i).toDouble());
  };
  telemetry["eastOffset"] = offset(1);
  telemetry["upOffset"] = offset(3);
  telemetry["hasRouteChange"] = !maneuvers.isEmpty();
  for (const auto &value : maneuvers) {
    const auto order = value.toObject();
    const double start = order["start_s"].toDouble();
    const double end = start + order["duration_s"].toDouble();
    if (seconds > end)
      continue;
    telemetry["taskStart"] = start;
    telemetry["taskPeak"] = (start + end) / 2;
    telemetry["taskEnd"] = end;
    break;
  }
  emit changed();
}

GZ_ADD_PLUGIN(FlightPanel, gz::gui::Plugin)
