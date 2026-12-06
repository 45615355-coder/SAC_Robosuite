/****************************************************************************
**
** Copyright (C) 2015 The Qt Company Ltd.
** Contact: http://www.qt.io/licensing/
**
** This file is part of the examples of the QtSerialBus module.
**
** $QT_BEGIN_LICENSE:BSD$
** You may use this file under the terms of the BSD license as follows:
**
** "Redistribution and use in source and binary forms, with or without
** modification, are permitted provided that the following conditions are
** met:
**   * Redistributions of source code must retain the above copyright
**     notice, this list of conditions and the following disclaimer.
**   * Redistributions in binary form must reproduce the above copyright
**     notice, this list of conditions and the following disclaimer in
**     the documentation and/or other materials provided with the
**     distribution.
**   * Neither the name of The Qt Company Ltd nor the names of its
**     contributors may be used to endorse or promote products derived
**     from this software without specific prior written permission.
**
**
** THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
** "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
** LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
** A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
** OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
** SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
** LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
** DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
** THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
** (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
** OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE."
**
** $QT_END_LICENSE$
**
****************************************************************************/

#ifndef MAINWINDOW_H
#define MAINWINDOW_H

#include <QMainWindow>
#include <QModbusDataUnit>
#include <QTimer>
#include <math.h>
#include "PIctrl.h"



QT_BEGIN_NAMESPACE

class QModbusClient;
class QModbusReply;

class QTimer;   //加入定时器循环读取状态信息


namespace Ui {
class MainWindow;
class SettingsDialog;
class  RealTimePlotDialog;
}

QT_END_NAMESPACE

class SettingsDialog;
class  RealTimePlotDialog;

class MainWindow : public QMainWindow
{
    Q_OBJECT

public:
    explicit MainWindow(QWidget *parent = nullptr);
    ~MainWindow();



private:
    void initActions();
    QModbusDataUnit readRequest(int) const;
    QModbusDataUnit writeRequest(int) const;
//    void WHR(int,QVector<quint16>);
    void WHR(int,quint16*);
	short sign(double a);


	void mainLoop(void);
	void printHelp(void);
	void initialize();
	  


private slots:
    void on_connectButton_clicked();
    void onStateChanged(int state);
    void handleTimeout();  //超时处理函数
    void readReady();

    void on_connectType_currentIndexChanged(int);
	void on_comboBox_ControlScale_currentIndexChanged(int index);

	void on_Btn_Start_clicked();
	void on_Btn_Stop_clicked();
	void on_Btn_Close_clicked();
	void on_Btn_FindZero_clicked();
	void on_Btn_Intial_clicked();

    void on_Btn_AddX_clicked();
    void on_Btn_SubtractX_clicked();
	void on_Btn_AddY_clicked();
    void on_Btn_SubtractY_clicked();
    void on_Btn_AddZ_clicked();
    void on_Btn_SubtractZ_clicked();
    void on_Btn_AddRotate_clicked();
    void on_Btn_SubtractRotate_clicked();
    void on_Btn_AddPitch_clicked();
    void on_Btn_SubtractPitch_clicked();
    void on_Btn_AddInsert_clicked();
    void on_Btn_SubtractInsert_clicked();

	void on_actionSaveRealTimeData_triggered();

	void on_Btn_PI_clicked();

protected:
	virtual void keyPressEvent(QKeyEvent *ev);
	virtual void keyReleaseEvent(QKeyEvent *ev);


private:
    Ui::MainWindow *ui;
    QModbusReply *lastRequest;
    QModbusClient *modbusDevice;
    SettingsDialog *m_settingsDialog;
    RealTimePlotDialog *m_realtimeplotdialog;
    QTimer *m_pTimer;
	//QVector<quint16> m_holdingRegisters;//存储写入的数据
	quint16 m_holdingRegisters[40] = {0};
    QModbusDataUnit unit;//存储读取状态信息
    int x,y,z,rotate,pitch,insert;//设置点动信息
    bool isWrittened= false;
    bool StartSave=false;
	bool StartMainHand = false;
	bool Startjog = false;
	bool StartImpedance = false;
	//运行时间统计
	long start_time=0;
	long end_time=0;



	PIctrl *m_pictrl;
};

#endif // MAINWINDOW_H


