#include "FlightPanel.hh"

#include <algorithm>
#include <cmath>

#include <QDir>
#include <QFile>
#include <QJsonDocument>
#include <QJsonObject>
#include <QQuaternion>
#include <gz/msgs/boolean.pb.h>
#include <gz/msgs/pose.pb.h>
#include <gz/plugin/Register.hh>

FlightPanel::FlightPanel()
    : trackPublisher(node.Advertise<gz::msgs::CameraTrack>("/gui/track"))
{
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
}

void FlightPanel::setMode(const QString &choice)
{
  if (choice != "wind" && choice != "calm")
    return;
  timer.stop();
  QFile file(QDir(replayDir).filePath(choice + "/flight.json"));
  QJsonObject data;
  if (file.open(QIODevice::ReadOnly))
    data = QJsonDocument::fromJson(file.readAll()).object();
  const auto recorded = data.value("frames").toArray();
  const auto values = data.value("telemetry").toArray();
  if (recorded.isEmpty() || values.size() != recorded.size())
  {
    error = QStringLiteral("Не удалось загрузить запись и телеметрию: ") + file.fileName();
    emit changed();
    return;
  }
  mode = choice;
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
  restart();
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
  if (!Ready() || !std::isfinite(time))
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
  qsizetype low = 0, high = frames.size() - 1;
  while (low < high)
  {
    const qsizetype mid = (low + high + 1) / 2;
    if (frames.at(mid).toArray().at(0).toDouble() <= time)
      low = mid;
    else
      high = mid - 1;
  }
  const auto a = frames.at(low).toArray();
  const auto b = frames.at(std::min(low + 1, frames.size() - 1)).toArray();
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
        + u*propellerAngles.at(std::min(low + 1, frames.size() - 1)).toDouble();
    const auto spin = QQuaternion::fromAxisAndAngle(1, 0, 0, float(angle * 180.0 / M_PI));
    accepted = place("diam20k_propeller", center + q.rotatedVector(propellerOffset), q * spin);
  }
  if (!accepted)
  {
    timer.stop();
    error = QStringLiteral("Gazebo не принял команду положения");
  }
  else
    error.clear();
  telemetry = measurements.at(low).toObject().toVariantMap();
  emit changed();
}

GZ_ADD_PLUGIN(FlightPanel, gz::gui::Plugin)
