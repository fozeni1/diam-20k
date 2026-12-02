#pragma once

#include <QElapsedTimer>
#include <QJsonArray>
#include <QTimer>
#include <QVector3D>
#include <QVariantMap>
#include <gz/gui/Plugin.hh>
#include <gz/msgs/cameratrack.pb.h>
#include <gz/transport/Node.hh>

class FlightPanel : public gz::gui::Plugin
{
  Q_OBJECT
  Q_PROPERTY(bool ready READ Ready NOTIFY changed)
  Q_PROPERTY(bool playing READ Playing NOTIFY changed)
  Q_PROPERTY(double time READ Time NOTIFY changed)
  Q_PROPERTY(double duration READ Duration NOTIFY changed)
  Q_PROPERTY(QString mode READ Mode NOTIFY changed)
  Q_PROPERTY(QString status READ Status NOTIFY changed)
  Q_PROPERTY(QString error READ Error NOTIFY changed)
  Q_PROPERTY(QVariantMap telemetry READ Telemetry NOTIFY changed)

public:
  Q_INVOKABLE FlightPanel();
  void LoadConfig(const tinyxml2::XMLElement *element) override;
  Q_INVOKABLE void togglePlay();
  Q_INVOKABLE void restart();
  Q_INVOKABLE void seek(double seconds);
  Q_INVOKABLE void setMode(const QString &mode);
  Q_INVOKABLE void follow();

  bool Ready() const { return !frames.isEmpty(); }
  bool Playing() const { return timer.isActive(); }
  double Time() const { return seconds; }
  double Duration() const { return duration; }
  QString Mode() const { return mode; }
  QString Status() const { return status; }
  QString Error() const { return error; }
  QVariantMap Telemetry() const { return telemetry; }

signals:
  void changed();

private:
  void render(double time);
  QTimer timer;
  QElapsedTimer clock;
  double startTime = 0;
  double seconds = 0;
  double duration = 0;
  QString replayDir;
  QString mode = "wind";
  QString status;
  QString error;
  QJsonArray frames;
  QJsonArray measurements;
  // Pusher propeller: a separate model turned about the body x axis.
  QJsonArray propellerAngles;
  QVector3D propellerOffset;
  QVariantMap telemetry;
  gz::transport::Node node;
  gz::transport::Node::Publisher trackPublisher;
};
