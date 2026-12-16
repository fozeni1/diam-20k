cmake_minimum_required(VERSION 3.22)
project(Diam20kFlightPanel LANGUAGES CXX)

set(CMAKE_AUTOMOC ON)
set(CMAKE_AUTORCC ON)
find_package(gz-gui QUIET)
if(gz-gui_FOUND)
  find_package(Qt6 REQUIRED COMPONENTS Core Concurrent Gui Quick QuickControls2)
  find_package(gz-transport REQUIRED)
  find_package(gz-msgs REQUIRED)
  set(panel_libs Qt6::Core Qt6::Concurrent Qt6::Gui Qt6::Quick Qt6::QuickControls2
      gz-gui::gz-gui gz-transport::gz-transport gz-msgs::gz-msgs)
else()
  find_package(Qt5 5.15 REQUIRED COMPONENTS Core Concurrent Gui Quick QuickControls2 Widgets)
  find_package(gz-gui8 REQUIRED)
  find_package(gz-transport13 REQUIRED)
  find_package(gz-msgs10 REQUIRED)
  set(panel_libs Qt5::Core Qt5::Concurrent Qt5::Gui Qt5::Quick Qt5::QuickControls2 Qt5::Widgets
      gz-gui8::gz-gui8 gz-transport13::gz-transport13 gz-msgs10::gz-msgs10)
endif()

add_library(FlightPanel SHARED FlightPanel.cc FlightPanel.hh FlightPanel.qrc)
target_compile_features(FlightPanel PRIVATE cxx_std_17)
target_link_libraries(FlightPanel PRIVATE ${panel_libs})
