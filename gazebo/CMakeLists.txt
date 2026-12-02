cmake_minimum_required(VERSION 3.22)
project(Diam20kFlightPanel LANGUAGES CXX)

set(CMAKE_AUTOMOC ON)
set(CMAKE_AUTORCC ON)
find_package(Qt6 REQUIRED COMPONENTS Core Gui Quick QuickControls2)
find_package(gz-gui REQUIRED)
find_package(gz-transport REQUIRED)
find_package(gz-msgs REQUIRED)

add_library(FlightPanel SHARED FlightPanel.cc FlightPanel.hh FlightPanel.qrc)
target_compile_features(FlightPanel PRIVATE cxx_std_17)
target_link_libraries(FlightPanel PRIVATE
  Qt6::Core Qt6::Gui Qt6::Quick Qt6::QuickControls2
  gz-gui::gz-gui gz-transport::gz-transport gz-msgs::gz-msgs)
