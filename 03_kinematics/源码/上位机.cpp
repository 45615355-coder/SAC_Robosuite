/****************************************************************************
**
** Copyright(C) 2015 The Qt Company Ltd.
** Contact: http://www.qt.io/licensing/
**
** This file is part of the examples of the QtSerialBus module.
**
** $QT_BEGIN_LICENSE : BSD$
* * You may use this file under the terms of the BSD license as follows :
**
** "Redistribution and use in source and binary forms, with or without
** modification, are permitted provided that the following conditions are
** met :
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
	** A PARTICULAR PURPOSE ARE DISCLAIMED.IN NO EVENT SHALL THE COPYRIGHT
	** OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
	** SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES(INCLUDING, BUT NOT
		** LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
		** DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
	** THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
	** (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
	** OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE."
	**
	** $QT_END_LICENSE$
	**
	****************************************************************************/

#include "mainwindow.h"
#include "ui_mainwindow.h"
#include "settingsdialog.h"
#include "realtimeplotdialog.h"

#include <QModbusTcpClient>
#include <QModbusRtuSerialMaster>
#include <QStandardItemModel>
#include <QStatusBar>
#include <QUrl>
#include<QKeyEvent>


#ifdef  _WIN64
#pragma warning (disable:4996)
#endif

#if defined(WIN32)
# include <windows.h>
# include <conio.h>
#else
# include "conio.h"
# include <string.h>
#endif

#include <stdio.h>
#include <assert.h>
#include <QDebug>

#include <math.h>


#include <limits>
#include <Windows.h>
#include "FLQQEye.h"
#include <iomanip>
#include <fstream>
#include <chrono>
#include <cmath>
using namespace std;
#define WIN32_LEAN_AND_MEAN
#define _WINSOCK_DEPRECATED_NO_WARNINGS 
//#include <winsock2.h>
//#include<WS2tcpip.h>
#pragma comment(lib,"ws2_32.lib")
#include "hLibrary.h"

///////////niezi!!!!
#include "stdafx.h"

short  d_mainhand_btn2 = 0;
int niezi_flag = 0;
int stop_flag = 1;
//Opcodes of all TMCL commands that can be used in direct mode
#define TMCL_ROR 1
#define TMCL_ROL 2
#define TMCL_MST 3
#define TMCL_MVP 4
#define TMCL_SAP 5
#define TMCL_GAP 6
#define TMCL_STAP 7
#define TMCL_RSAP 8
#define TMCL_SGP 9
#define TMCL_GGP 10
#define TMCL_STGP 11
#define TMCL_RSGP 12
#define TMCL_RFS 13
#define TMCL_SIO 14
#define TMCL_GIO 15
#define TMCL_SCO 30
#define TMCL_GCO 31
#define TMCL_CCO 32

//Opcodes of TMCL control functions (to be used to run or abort a TMCL program in the module)
#define TMCL_APPL_STOP 128
#define TMCL_APPL_RUN 129
#define TMCL_APPL_RESET 131

//Options for MVP commandds
#define MVP_ABS 0
#define MVP_REL 1
#define MVP_COORD 2

//Options for RFS command
#define RFS_START 0
#define RFS_STOP 1
#define RFS_STATUS 2

#define FALSE 0
#define TRUE 1

//Result codes for GetResult
#define TMCL_RESULT_OK 0
#define TMCL_RESULT_NOT_READY 1
#define TMCL_RESULT_CHECKSUM_ERROR 2


//Open serial interface
//Usage: ComHandle=OpenRS232("COM1", CBR_9600)
HANDLE OpenRS232(const wchar_t* ComName, DWORD BaudRate)
{
	HANDLE ComHandle;
	DCB CommDCB = { 0 }; // 初始化为0更安全
	COMMTIMEOUTS CommTimeouts;

	ComHandle = CreateFileW(ComName, GENERIC_READ | GENERIC_WRITE, 0, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
	if (ComHandle == INVALID_HANDLE_VALUE) {
		return INVALID_HANDLE_VALUE;
	}

	// 初始化 DCB 结构
	CommDCB.DCBlength = sizeof(DCB);
	if (!GetCommState(ComHandle, &CommDCB)) {
		CloseHandle(ComHandle);
		return INVALID_HANDLE_VALUE;
	}

	CommDCB.BaudRate = BaudRate;
	CommDCB.Parity = NOPARITY;
	CommDCB.StopBits = ONESTOPBIT;
	CommDCB.ByteSize = 8;

	CommDCB.fBinary = TRUE;
	CommDCB.fParity = FALSE;
	CommDCB.fOutxCtsFlow = FALSE;
	CommDCB.fOutxDsrFlow = FALSE;
	CommDCB.fDtrControl = DTR_CONTROL_DISABLE;
	CommDCB.fDsrSensitivity = FALSE;
	CommDCB.fTXContinueOnXoff = FALSE;
	CommDCB.fOutX = FALSE;
	CommDCB.fInX = FALSE;
	CommDCB.fErrorChar = FALSE;
	CommDCB.fNull = FALSE;
	CommDCB.fRtsControl = RTS_CONTROL_TOGGLE;
	CommDCB.fAbortOnError = FALSE;

	if (!SetCommState(ComHandle, &CommDCB)) {
		CloseHandle(ComHandle);
		return INVALID_HANDLE_VALUE;
	}

	SetupComm(ComHandle, 100, 100);

	if (!GetCommTimeouts(ComHandle, &CommTimeouts)) {
		CloseHandle(ComHandle);
		return INVALID_HANDLE_VALUE;
	}

	CommTimeouts.ReadIntervalTimeout = MAXDWORD;
	CommTimeouts.ReadTotalTimeoutMultiplier = 0;
	CommTimeouts.ReadTotalTimeoutConstant = 0;

	if (!SetCommTimeouts(ComHandle, &CommTimeouts)) {
		CloseHandle(ComHandle);
		return INVALID_HANDLE_VALUE;
	}

	return ComHandle;
}


//Close the serial port
//Usage: CloseRS232(ComHandle);
void CloseRS232(HANDLE Handle)
{
	CloseHandle(Handle);
}


//Send a binary TMCL command
//e.g.  SendCmd(ComHandle, 1, TMCL_MVP, MVP_ABS, 1, 50000);   will be MVP ABS, 1, 50000 for a module with address 1
//Parameters: Handle: Handle of the serial port (returned by OpenRS232).
//            Address: address of the module (factory default is 1).
//            Command: the TMCL command (see the constants at the begiining of this file)
//            Type:    the "Type" parameter of the TMCL command (set to 0 if unused)
//            Motor:   the motor number (set to 0 if unused)
//            Value:   the "Value" parameter (depending on the command, set to 0 if unused)
void SendCmd(HANDLE Handle, UCHAR Address, UCHAR Command, UCHAR Type, UCHAR Motor, INT Value)
{
	UCHAR TxBuffer[9];
	DWORD BytesWritten;
	int i;

	TxBuffer[0] = Address;
	TxBuffer[1] = Command;
	TxBuffer[2] = Type;
	TxBuffer[3] = Motor;
	TxBuffer[4] = Value >> 24;
	TxBuffer[5] = Value >> 16;
	TxBuffer[6] = Value >> 8;
	TxBuffer[7] = Value & 0xff;
	TxBuffer[8] = 0;
	for (i = 0; i < 8; i++)
		TxBuffer[8] += TxBuffer[i];

	//Send the datagram
	WriteFile(Handle, TxBuffer, 9, &BytesWritten, NULL);
}


//Read the result that is returned by the module
//Parameters: Handle: handle of the serial port, as returned by OpenRS232
//            Address: pointer to variable to hold the reply address returned by the module
//            Status: pointer to variable to hold the status returned by the module (100 means okay)
//            Value: pointer to variable to hold the value returned by the module
//Return value: TMCL_RESULT_OK: result has been read without errors
//              TMCL_RESULT_NOT_READY: not enough bytes read so far (try again)
//              TMCL_RESULT_CHECKSUM_ERROR: checksum of reply packet wrong
UCHAR GetResult(HANDLE Handle, UCHAR* Address, UCHAR* Status, int* Value)
{
	UCHAR RxBuffer[9], Checksum;
	DWORD Errors, BytesRead;
	COMSTAT ComStat;
	int i;

	//Check if enough bytes can be read
	ClearCommError(Handle, &Errors, &ComStat);
	if (ComStat.cbInQue > 8)
	{
		//Receive
		ReadFile(Handle, RxBuffer, 9, &BytesRead, NULL);

		Checksum = 0;
		for (i = 0; i < 8; i++)
			Checksum += RxBuffer[i];

		if (Checksum != RxBuffer[8]) return TMCL_RESULT_CHECKSUM_ERROR;

		*Address = RxBuffer[0];
		*Status = RxBuffer[2];
		*Value = (RxBuffer[4] << 24) | (RxBuffer[5] << 16) | (RxBuffer[6] << 8) | RxBuffer[7];
	}
	else return TMCL_RESULT_NOT_READY;

	return TMCL_RESULT_OK;
}


void nieziThread() {
	int i;
	int Type, Motor;
	UCHAR Address, Status;
	int	Value, Timeout;

	HANDLE RS232Handle;

	RS232Handle = OpenRS232(L"COM3", 9600);
	while (stop_flag) {
		//if (niezi_flag == 0) {
		//	SendCmd(RS232Handle, 1, TMCL_MVP, 0, 0, -10000);  //SendCmd(RS232Handle, 1, TMCL_MVP, Type, Motor, Position);  //("Type (0=ABS, 1=REL, 2=COORD):")
		//	sleep(1);
		//	niezi_flag = 1;
		//}
		if ((niezi_flag == 0) && (d_mainhand_btn2 == 1)) {
			SendCmd(RS232Handle, 1, TMCL_MVP, 0, 0, -9000);  //SendCmd(RS232Handle, 1, TMCL_MVP, Type, Motor, Position);  //("Type (0=ABS, 1=REL, 2=COORD):")
			sleep(1);
			niezi_flag = 1;
		}
		else if ((niezi_flag == 1) && (d_mainhand_btn2 == 0)) {
			SendCmd(RS232Handle, 1, TMCL_MVP, 0, 0, 0);  //SendCmd(RS232Handle, 1, TMCL_MVP, Type, Motor, Position);  //("Type (0=ABS, 1=REL, 2=COORD):")
			sleep(1);
			niezi_flag = 0;
		}
	}
	CloseRS232(RS232Handle);
}
//六维力
double FBG_mean_value[4] = { 0 };
double flag_wage = 0;
double FBG_WAGE_1;
double FBG_WAGE_2;
double FBG_WAGE_3;
double FBG_WAGE_4;
int sign_startinjection = 0;
int padel_left_flag = 0;
int a = 0;

//class lmyThread : public QThread
void lmyThread()
{
	//public:
		//void run()

	std::string ipAddress, instrumentName;
	ipAddress = "10.0.0.55";
	instrumentName = "Hyperion_2";
	//std::string newIPAddress = "10.0.41.2";
	std::cout << "Testing creation of Hyperion object" << std::endl;

	Hyperion* hypInst;
	hypInst = new Hyperion(ipAddress, 51971, 5000);
	std::string fwVersion, fPGAVersion, hLibraryVersion, serialNumber;
	std::cout << "Getting Version information" << std::endl;
	serialNumber = hypInst->get_serial_number();
	hypInst->get_version(fwVersion, fPGAVersion, hLibraryVersion);


	hypInst->set_instrument_name(instrumentName);
	std::string readInstrumentName = hypInst->get_instrument_name();
	hypInst->enable_peak_streaming(1);
	hACQPeaks peaks_ = hypInst->stream_peaks();

	int  fliter_mean_times = 10;
	double FBG_values[4][10] = { 0 };

	double FBG_sum[4] = { 0 };

	//ofstream Thread_test;
	//Thread_test.precision(10);
	//Thread_test.open("Thread_test.txt");

	int FBG_cycle_times = 0;
	while (1)
	{
		peaks_ = hypInst->stream_peaks();

		FBG_values[0][fliter_mean_times - 1] = (peaks_.get_channel(1))[0];
		FBG_values[1][fliter_mean_times - 1] = (peaks_.get_channel(2))[0];
		FBG_values[2][fliter_mean_times - 1] = (peaks_.get_channel(3))[0];
		//FBG_values[3][fliter_mean_times - 1] = (peaks_.get_channel(4))[0];

		FBG_sum[0] = 0;
		FBG_sum[1] = 0;
		FBG_sum[2] = 0;
		//FBG_sum[3] = 0;
		for (int i = 0; i < 4; i++)
		{
			for (int j = 0; j < fliter_mean_times - 1; j++)
			{
				FBG_values[i][j] = FBG_values[i][j + 1];
				FBG_sum[i] += FBG_values[i][j];
			}
		}
		FBG_mean_value[0] = FBG_sum[0] / (fliter_mean_times - 1);
		FBG_mean_value[1] = FBG_sum[1] / (fliter_mean_times - 1);
		FBG_mean_value[2] = FBG_sum[2] / (fliter_mean_times - 1);
		//FBG_mean_value[3] = FBG_sum[3] / (fliter_mean_times - 1);
		FBG_cycle_times++;
		if (FBG_cycle_times > 10)
			//if (FBG_cycle_times > 10 )
		{
			//Thread_test << FBG_mean_value[0] << "||||" << FBG_mean_value[1] << "||||" << FBG_mean_value[2] << "||||" << time(nullptr) << "||||" << padel_left_flag << endl;
			FBG_cycle_times = 0;
		}
		if (FBG_cycle_times > 5000000)
		{
			FBG_cycle_times = 0;
		}
		else {}
	}



}

// 高精度延迟函数：延迟指定的微秒数（busy wait）
void high_precision_delay_us(uint64_t microseconds) {
	auto start = std::chrono::high_resolution_clock::now();
	auto duration = std::chrono::microseconds(microseconds);
	while (std::chrono::high_resolution_clock::now() - start < duration) {
		// 忙等待（CPU 忙循环）
	}
}
int netIntArray[14] = { 0 };
double doubleArray[10] = { 0 };

void tcpThread() {


	DWORD dwSn = 680;
	//std::cin.ignore((std::numeric_limits<std::streamsize>::max)(), '\n');

	int iID;

	iID = openDevice(dwSn);
	std::cout << iID << std::endl;
	if (iID < 0)
	{
		printf("Open device error! %d\n", dwSn);
		std::cout << "程序结束，按回车键退出..." << std::endl;
		std::cin.get(); // 等待用户按 Enter
		exit(EXIT_FAILURE);
	}
	startServoLoop(NULL, NULL);
	enableForces();

	byte switchStatus;



	int j = 0;
	std::ofstream ofs("positions.txt");





	while (true) {


		j++;
		double fJoints[8], fForce[3];
		getJoints(fJoints);
		getSwitch(switchStatus);

		double Looprate = getServoLoopRate();


		fForce[0] = 0;
		fForce[1] = 0;
		fForce[2] = 0;// (fJoints[4]) * 0.15;//沿杆力 
		sendForce(fForce);


		auto t1 = std::chrono::high_resolution_clock::now();
		high_precision_delay_us(20000);  // 延迟 50 微秒
		auto t2 = std::chrono::high_resolution_clock::now();

		auto actual_delay = std::chrono::duration_cast<std::chrono::microseconds>(t2 - t1).count();

		// ofs<<fJoints[0]<<","<<fJoints[1]<<","<<fJoints[2]<<","<<fJoints[3]<<","<<std::endl;
		// ofs<<fForce[0]<<","<<fForce[1]<<","<<std::endl;
		ofs << fJoints[0] << "," << fJoints[1] << "," << fJoints[2] << "," << fJoints[3] << ",";
		ofs << fForce[0] << "," << fForce[1] << "," << "刷新率：" << Looprate << "实际延迟" << actual_delay;

		// 使用 system_clock 获取当前时间点（带日期信息）
		auto now = std::chrono::system_clock::now();

		// 转换为 time_t，便于输出年月日时分秒
		auto now_time_t = std::chrono::system_clock::to_time_t(now);
		std::tm now_tm;
		localtime_s(&now_tm, &now_time_t);
		// 获取微秒部分
		auto duration = now.time_since_epoch();
		auto micros = std::chrono::duration_cast<std::chrono::microseconds>(duration).count() % 1000000;

		// 输出时间（精确到秒）

		ofs << "当前时间: "
			<< std::put_time(&now_tm, "%Y-%m-%d %H:%M:%S")// 年-月-日 时:分:秒
			<< "." << std::setw(3) << std::setfill('0') << micros // 毫秒部分，保证3位数
			<< std::endl;
		for (int i = 7; i >= 0; i--) {  // 从最高位到最低位
			int bitVal = !!(switchStatus & (1 << i));  // 0 或 1
			ofs << "Bit" << i << ": " << bitVal << std::endl;
		}
		if (j % 10000 == 0)
		{
			std::cout << fJoints[0] << "," << fJoints[1] << "," << fJoints[2] << "," << fJoints[3] << "," << std::endl;
			std::cout << fForce[0] << "," << fForce[1] << "," << std::endl;
			// 获取当前时间点
			auto now = std::chrono::system_clock::now();

			// 将当前时间点转换为 time_t
			std::time_t now_c = std::chrono::system_clock::to_time_t(now);

			// 将 time_t 转换为 tm 结构体
			std::tm now_tm;
			localtime_s(&now_tm, &now_time_t);

			// 获取当前时间的毫秒部分
			auto duration = now.time_since_epoch();
			auto milliseconds = std::chrono::duration_cast<std::chrono::milliseconds>(duration).count() % 1000;

			// 输出当前时间，包含毫秒
			std::cout << "当前时间: "
				<< std::put_time(&now_tm, "%Y-%m-%d %H:%M:%S") // 年-月-日 时:分:秒
				<< "." << std::setw(3) << std::setfill('0') << milliseconds // 毫秒部分，保证3位数
				<< std::endl;
			std::cout << "Button1: " << ((switchStatus & 0x80) ? "Pressed" : "Released") << std::endl;
			std::cout << "Button2: " << ((switchStatus & 0x20) ? "Pressed" : "Released") << std::endl;
		}
		// std::this_thread::sleep_for(std::chrono::duration<long long, std::micro>(50));



		netIntArray[2] = !!(switchStatus & (1 << 5));
		netIntArray[3] = 0;
		for (int i = 0; i < 5; i++)  doubleArray[i] = fJoints[i];
	}

}











enum ModbusConnection {
	Serial,
	Tcp
};


void MainWindow::printHelp(void)
{
	qDebug() << "Press and release the stylus button to print out the current device location.\n Press and hold the stylus button to exit the application\n";

}





void MainWindow::initialize()
{

}

MainWindow::MainWindow(QWidget* parent)
	: QMainWindow(parent)
	, ui(new Ui::MainWindow)
	, lastRequest(nullptr)
	, modbusDevice(nullptr)
{
	ui->setupUi(this);

	m_settingsDialog = new SettingsDialog(this);
	m_realtimeplotdialog = new RealTimePlotDialog(this);

	m_pTimer = new QTimer(this);
	connect(m_pTimer, SIGNAL(timeout()), this, SLOT(handleTimeout()));

	initActions();
	isWrittened = false;
	StartSave = false;

	for (int i = 0; i < 12; i++)
	{
		m_holdingRegisters[i] = 0;
	}

	std::thread t(tcpThread); // 启动线程
	t.detach(); // 后台线程运行，不阻塞主线程
	//lmyThread ot;
	//ot.start();
	std::thread fbgt(lmyThread); // 启动线程
    fbgt.detach(); // 后台线程运行，不阻塞主线程
	std::thread v(nieziThread); // 启动线程
	v.detach(); // 后台线程运行，不阻塞主线程

	ui->connectType->setCurrentIndex(1);
	ui->portEdit->setText(QLatin1Literal("192.168.1.3:502"));
	on_connectType_currentIndexChanged(1);

	ui->lineEdit_FootSwitch_1->setText("0");
	ui->lineEdit_FootSwitch_2->setText("0");
	//this->grabKeyboard();//!!!必须，使其具有捕获键盘事件的能力



}

//析构函数
MainWindow::~MainWindow()
{
	if (modbusDevice)
		modbusDevice->disconnectDevice();
	delete modbusDevice;

	delete ui;
}

void MainWindow::initActions()
{
	x = 0;
	y = 0;
	z = 0;
	rotate = 0;
	pitch = 0;
	insert = 0;


	ui->actionConnect->setEnabled(true);
	ui->actionDisconnect->setEnabled(false);
	ui->actionExit->setEnabled(true);
	ui->actionOptions->setEnabled(true);


	ui->groupBox->setEnabled(false);
	ui->groupBox_2->setEnabled(false);
	ui->groupBox_3->setEnabled(false);


	//点击连接后进入处理函数，链接成功就新建界面
	connect(ui->actionConnect, &QAction::triggered,
		this, &MainWindow::on_connectButton_clicked);
	connect(ui->actionDisconnect, &QAction::triggered,
		this, &MainWindow::on_connectButton_clicked);

	connect(ui->actionExit, &QAction::triggered, this, &QMainWindow::close);

	//显示设置modbus设置各个位的窗口！！
	connect(ui->actionOptions, &QAction::triggered, m_settingsDialog, &QDialog::show);

	connect(ui->actionRealimePlot, &QAction::triggered, m_realtimeplotdialog, &QDialog::show);



}



//当选择不同的MODBUS通讯方式时，新建modbusdevice，一些文字框初始化，检测是否创建modbusdevice成功
void MainWindow::on_connectType_currentIndexChanged(int index)
{
	if (modbusDevice) {
		modbusDevice->disconnectDevice();
		delete modbusDevice;
		modbusDevice = nullptr;
	}

	auto type = static_cast<ModbusConnection> (index);
	if (type == Serial) {
		modbusDevice = new QModbusRtuSerialMaster(this);
	}
	else if (type == Tcp) {
		modbusDevice = new QModbusTcpClient(this);//建立modbus tcp服务端
		if (ui->portEdit->text().isEmpty())
			ui->portEdit->setText(QLatin1Literal("192.168.1.3:502"));
	}

	connect(modbusDevice, &QModbusClient::errorOccurred, [this](QModbusDevice::Error)
		{
			statusBar()->showMessage(modbusDevice->errorString(), 5000);
			ui->groupBox->setEnabled(false);
			ui->groupBox_2->setEnabled(false);
			ui->groupBox_3->setEnabled(false);
			if (m_pTimer->isActive())
			{
				m_pTimer->stop();
			}
		});

	if (!modbusDevice) {
		ui->connectButton->setDisabled(true);
		if (type == Serial)
			statusBar()->showMessage(tr("Could not create Modbus master."), 5000);
		else
			statusBar()->showMessage(tr("Could not create Modbus client."), 5000);
	}
	else
	{
		connect(modbusDevice, &QModbusClient::stateChanged,
			this, &MainWindow::onStateChanged);//当modbus连接状态改变时调用
	}
}

//点击connect后，针对不同modbus方式进行初始化设置
void MainWindow::on_connectButton_clicked()
{
	if (!modbusDevice)
		return;
	statusBar()->clearMessage();
	if (modbusDevice->state() != QModbusDevice::ConnectedState)
	{//如果处在非连接状态，进行连接
		//进行串口连接
		if (static_cast<ModbusConnection> (ui->connectType->currentIndex()) == Serial) {//串口型连接
			modbusDevice->setConnectionParameter(QModbusDevice::SerialPortNameParameter,
				ui->portEdit->text());//获取串口端口,下面设置各种参数
			modbusDevice->setConnectionParameter(QModbusDevice::SerialParityParameter,
				m_settingsDialog->settings().parity);//偶校验
			modbusDevice->setConnectionParameter(QModbusDevice::SerialBaudRateParameter,
				m_settingsDialog->settings().baud);//波特率
			modbusDevice->setConnectionParameter(QModbusDevice::SerialDataBitsParameter,
				m_settingsDialog->settings().dataBits);//数据长度
			modbusDevice->setConnectionParameter(QModbusDevice::SerialStopBitsParameter,
				m_settingsDialog->settings().stopBits);//停止位
		}
		else
		{


			const QUrl url = QUrl::fromUserInput(ui->portEdit->text());
			modbusDevice->setConnectionParameter(QModbusDevice::NetworkPortParameter, url.port());//端口
			modbusDevice->setConnectionParameter(QModbusDevice::NetworkAddressParameter, url.host());//主机


		}
		modbusDevice->setTimeout(m_settingsDialog->settings().responseTime);//连接超时1S
		modbusDevice->setNumberOfRetries(m_settingsDialog->settings().numberOfRetries);//连接失败重试三次连接
		if (!modbusDevice->connectDevice())
		{
			statusBar()->showMessage(tr("Connect failed: ") + modbusDevice->errorString(), 5000);
		}
		else
		{//连接成功的处理
			 //开启定时器	
			m_pTimer->start(30);  //200MS定时循环，最快30ms

			ui->actionConnect->setEnabled(false);
			ui->actionDisconnect->setEnabled(true);
			ui->groupBox->setEnabled(false);
			ui->groupBox_2->setEnabled(true);
			ui->groupBox_3->setEnabled(true);

			ui->Btn_Start->setEnabled(true);
			ui->Btn_Stop->setEnabled(false);
			ui->Btn_FindZero->setEnabled(true);
			ui->Btn_Intial->setEnabled(true);

			m_holdingRegisters[0] = 16;//回到停止位
			//m_holdingRegisters[0] = 1000;//回到停止位
			m_holdingRegisters[1] = 0;


		}
	}
	else
	{

		ui->actionConnect->setEnabled(true);
		ui->actionDisconnect->setEnabled(false);
		ui->groupBox->setEnabled(false);
		ui->groupBox_2->setEnabled(false);
		ui->groupBox_3->setEnabled(false);

		ui->Btn_Start->setEnabled(true);
		ui->Btn_Stop->setEnabled(false);

		if (m_pTimer->isActive())
		{
			m_pTimer->stop();
		}
		m_holdingRegisters[0] = 16;//回到停止位
		m_holdingRegisters[1] = 0;
		handleTimeout();//写入上面的寄存器的值
		modbusDevice->disconnectDevice();
	}

}

short MainWindow::sign(double a)//定义速度位置的正负符号
{
	if (a < 0)
		return -1;
	else if (a == 0)
		return 0;
	else
		return 1;
}



//成功连接后设置一些部件不可用，一些部件上的文字改变
void MainWindow::onStateChanged(int state)
{
	bool connected = (state != QModbusDevice::UnconnectedState);
	ui->actionConnect->setEnabled(!connected);
	ui->actionDisconnect->setEnabled(connected);

	if (state == QModbusDevice::UnconnectedState)
	{
		ui->connectButton->setText(tr("Connect"));
		ui->groupBox->setEnabled(false);
		ui->groupBox_2->setEnabled(false);
		ui->groupBox_3->setEnabled(false);
		if (m_pTimer->isActive())
		{
			m_pTimer->stop();
		}
	}

	else if (state == QModbusDevice::ConnectedState)
	{
		ui->connectButton->setText(tr("Disconnect"));
		ui->groupBox->setEnabled(false);
		ui->groupBox_2->setEnabled(true);
		ui->groupBox_3->setEnabled(true);
	}
}
//超时处理函数,进行modbus通讯读取状态参数
void MainWindow::handleTimeout()
{
	//六维力

	//进行modbus通讯，读取状态
	if (!modbusDevice)
		return;//如果设备没有被创建就返回
	statusBar()->clearMessage();


	double d_mainhand[6] = { 0 };
	//写入主手的位置信息,踏板信息
	if (StartMainHand == true)
	{
		double NEW_allPeaks[4];
		short  s_Force_X = 0;
		double Force_X_1 = 0;
		double Force_Y_1 = 0;
		//double Force_X_2 = 0;
		//double Force_Y_2 = 0;
		double Deta_allPeaks1;
		double Deta_allPeaks2;
		double Deta_allPeaks3;
		//double Deta_allPeaks4;
		double  FBG_force[12] = { 0 };//2个对应一速度或位置，分别为整数部分和小数部分

		if (flag_wage < 300)
		{
			NEW_allPeaks[0] = FBG_mean_value[0];
			NEW_allPeaks[1] = FBG_mean_value[1];
			NEW_allPeaks[2] = FBG_mean_value[2];
			//NEW_allPeaks[3] = FBG_mean_value[3];
			FBG_WAGE_1 += NEW_allPeaks[0];
			FBG_WAGE_2 += NEW_allPeaks[1];
			FBG_WAGE_3 += NEW_allPeaks[2];
			//FBG_WAGE_4 += NEW_allPeaks[3];
			//	ui->lineEdit_start->setText("wait");
			if (flag_wage == 299)
			{
				FBG_WAGE_1 = FBG_WAGE_1 / 300;
				FBG_WAGE_2 = FBG_WAGE_2 / 300;
				FBG_WAGE_3 = FBG_WAGE_3 / 300;
				//FBG_WAGE_4 = FBG_WAGE_4 / 300;
				a = 1;
			}
			flag_wage++;
		}

		Deta_allPeaks1 = FBG_mean_value[0] - FBG_WAGE_1;
		Deta_allPeaks2 = FBG_mean_value[1] - FBG_WAGE_2;
		Deta_allPeaks3 = FBG_mean_value[2] - FBG_WAGE_3;
		//Deta_allPeaks4 = FBG_mean_value[3] - FBG_WAGE_4;

		Force_X_1 = -152.3452 * Deta_allPeaks1 + 174.5217 * Deta_allPeaks2 + 185.0455 * Deta_allPeaks3 ; //+ 1.1387
		Force_Y_1 = 147.4487 * Deta_allPeaks1 + 236.9757 * Deta_allPeaks2 - 303.9095 * Deta_allPeaks3 ;  //- 2.293
		//Force_X_2 = 339.7292 * Deta_allPeaks3 + 119.0723 * Deta_allPeaks4;
		//Force_Y_2 = -10.7938 * Deta_allPeaks3 - 320.6946 * Deta_allPeaks4;
		if (a == 1)
		{
			FBG_force[0] = sign(Force_X_1);
			FBG_force[2] = modf(Force_X_1 * FBG_force[0], &FBG_force[1]);//&中存放整数部分,返回值中存放小数部分,
			m_holdingRegisters[27] = FBG_force[0];
			m_holdingRegisters[28] = FBG_force[1];
			m_holdingRegisters[29] = FBG_force[2] * 10000;
			FBG_force[3] = sign(Force_Y_1);
			FBG_force[5] = modf(Force_Y_1 * FBG_force[3], &FBG_force[4]);//&中存放整数部分,返回值中存放小数部分,
			m_holdingRegisters[30] = FBG_force[3];
			m_holdingRegisters[31] = FBG_force[4];
			m_holdingRegisters[32] = FBG_force[5] * 10000;
			//FBG_force[6] = sign(Force_X_2);
			//FBG_force[8] = modf(Force_X_2 * FBG_force[6], &FBG_force[7]);//&中存放整数部分,返回值中存放小数部分,
			//m_holdingRegisters[33] = FBG_force[6];
			//m_holdingRegisters[34] = FBG_force[7];
			//m_holdingRegisters[35] = FBG_force[8] * 10000;
			//FBG_force[9] = sign(Force_Y_2);
			//FBG_force[11] = modf(Force_Y_2 * FBG_force[9], &FBG_force[10]);//&中存放整数部分,返回值中存放小数部分,
			//m_holdingRegisters[36] = FBG_force[9];
			//m_holdingRegisters[37] = FBG_force[10];
			//m_holdingRegisters[38] = FBG_force[11] * 10000;
			//m_holdingRegisters[39] = 1;
			QString FBG1 = QString::number(Force_X_1);
			QString FBG2 = QString::number(Force_Y_1);
			//QString FBG3 = QString::number(Force_X_2);
			//QString FBG4 = QString::number(Force_Y_2);
			ui->lineEdit_XVelocity->setText(FBG1);
			ui->lineEdit_XPosition->setText(FBG2);
			//ui->lineEdit_YVelocity->setText(FBG4);
			//ui->lineEdit_YPosition->setText(FBG3);
		}


		d_mainhand[0] = doubleArray[0];
		d_mainhand[1] = doubleArray[1];
		d_mainhand[2] = doubleArray[2];
		d_mainhand[3] = doubleArray[0];
		d_mainhand[4] = doubleArray[1];
		d_mainhand[5] = doubleArray[2];

		short  d_mainhand_btn1 = netIntArray[2];
		

		if (doubleArray[4] < 0.8) d_mainhand_btn2 = 1;
		else d_mainhand_btn2 = 0;


		//写入上位机主手状态
		ui->lineEdit_mainhand_x->setText(QString::number(d_mainhand[0]));
		ui->lineEdit_mainhand_y->setText(QString::number(d_mainhand[1]));
		ui->lineEdit_mainhand_z->setText(QString::number(d_mainhand[2]));
		ui->lineEdit_mainhand_Vx->setText(QString::number(d_mainhand[3]));
		ui->lineEdit_mainhand_Vy->setText(QString::number(d_mainhand[4]));
		ui->lineEdit_mainhand_Vz->setText(QString::number(d_mainhand[5]));
		ui->lineEdit_mainhand_btn1->setText(QString::number(d_mainhand_btn1));
		ui->lineEdit_mainhand_btn2->setText(QString::number(d_mainhand_btn2));



		//double转两个ushort类型存储，分别存储整数和小数位
		short sign_mainhand[6] = { 0 };//分别对应xyz和相应速度的符号
		double dd_mainhand[12] = { 0 };
		unsigned short  ss_mainhand[12] = { 0 };//2个对应一速度或位置，分别为整数部分和小数部分
		unsigned short  sign_i_d_mainhand[18] = { 0 };//符号，位置，速度一起整合



		for (int i = 0; i < 6; i++)
		{
			sign_mainhand[i] = sign(d_mainhand[i]);

			dd_mainhand[2 * i + 1] = modf(d_mainhand[i] * sign_mainhand[i], &dd_mainhand[2 * i]);//&中存放整数部分,返回值中存放小数部分,
			ss_mainhand[2 * i] = dd_mainhand[2 * i];
			ss_mainhand[2 * i + 1] = dd_mainhand[2 * i + 1] * 10000;//保留4位小数

			sign_i_d_mainhand[3 * i] = sign_mainhand[i];//合成一个数组直接写入寄存器中
			sign_i_d_mainhand[3 * i + 1] = ss_mainhand[2 * i];
			sign_i_d_mainhand[3 * i + 2] = ss_mainhand[2 * i + 1];
		}


		//modbus寄存器写入


		for (int i = 0; i < 18; i++)
		{
			m_holdingRegisters[3 + i] = sign_i_d_mainhand[i];
		}


		m_holdingRegisters[24] = d_mainhand_btn1;//主手按钮
		m_holdingRegisters[25] = d_mainhand_btn2;

		start_time = end_time;
		end_time = GetTickCount();
		qDebug() << "run time:" << (end_time - start_time) << "ms!" << endl;//差值即执行时间
	}

	//脚踏开关的写入
	QString str_FootSwitch_1 = ui->lineEdit_FootSwitch_1->text();
	QString str_FootSwitch_2 = ui->lineEdit_FootSwitch_2->text();
	m_holdingRegisters[22] = str_FootSwitch_1.toShort();//脚踏开关
	m_holdingRegisters[23] = str_FootSwitch_2.toShort();


	//寄存器写入读取操作
	QModbusDataUnit writeUnit = writeRequest(0);
	for (uint i = 0; i < writeUnit.valueCount(); i++) {
		writeUnit.setValue(i, m_holdingRegisters[i]);
	}
	if (auto* reply = modbusDevice->sendReadWriteRequest(readRequest(0), writeUnit, ui->serverEdit->value()))
	{
		if (!reply->isFinished())
			connect(reply, &QModbusReply::finished, this, &MainWindow::readReady);
		else
			delete reply; // broadcast replies return immediately
	}
	else {
		statusBar()->showMessage(tr("Read error: ") + modbusDevice->errorString(), 5000);
	}



	//判断m_realtimeplot是否启动，启动的话进行实时绘图
	if (m_realtimeplotdialog->is_opened == true && m_realtimeplotdialog->StartPlot == true)
	{
		//检测到开始绘图传入数据
		m_realtimeplotdialog->RealTimeDataPlot(unit);
	}



	if (StartSave == true)
	{
		//检测到开始写入
		StartSave = true;
		QDateTime time = QDateTime::currentDateTime();
		QString dateTime = time.toString("MM-dd-hh-mm");
		QString str = QString("Data%1.txt").arg(dateTime);
		QFile file1(str);
		if (!file1.open(QIODevice::WriteOnly | QIODevice::Append))
		{
			QMessageBox::warning(this, "file write", "can't open", QMessageBox::Yes);
		}
		QTextStream in(&file1);

		if (m_holdingRegisters[24] == 1)//说明按钮已经被按下
		{
			for (int i = 0; i < 6; i++)
			{
				if (i == 5)
					in << QString::number(d_mainhand[i]) << "\r\n";
				else
					in << QString::number(d_mainhand[i]) << " ";
			}
		}
	}


}

//写入状态信息
void MainWindow::readReady()
{
	//它尝试将它的参数cast成尖括号内的对象类型，如果对象是正确的类型（运行时决定）则返回非零，否则返回0，说明对象类型不兼容。
	auto reply = qobject_cast<QModbusReply*>(sender());//QModbusReply这个类存储了来自client的数据,sender()返回发送信号的对象的指针
	if (!reply)
		return;
	if (reply->error() == QModbusDevice::NoError) {
		unit = reply->result();
		isWrittened = true;//标志位，说明已经读入数据

		//读入的力矩传感器数据处理
		int iFT[6] = { 0 };
		double  dFT[6] = { 0 };
		for (int i = 0; i < 6; i++)
		{
			iFT[i] |= unit.value(26 + 2 * i);
			iFT[i] = (iFT[i] << 16) | (unit.value(26 + 1 + 2 * i) & 0x0000ffff);
			dFT[i] = (double)iFT[i] / 1000000;
		}

		//以下为给主手施加力
		double  dFTXYZ[3] = { 0 };
		for (int i = 0; i < 3; i++)
		{
			dFTXYZ[i] = dFT[i];
			if (dFTXYZ[i] > 2)
			{
				dFTXYZ[i] = 2;
			}
			else if (dFTXYZ[i] < -2)
			{
				dFTXYZ[i] = -2;
			}
		}
		//SensorForceXYZ.set(dFTXYZ[0], dFTXYZ[1], dFTXYZ[2]);//写入反馈的力



		//显示力传感器数值
		ui->lineEdit_Fx->setText(QString::number(dFT[0]));
		ui->lineEdit_Fy->setText(QString::number(dFT[1]));
		ui->lineEdit_Fz->setText(QString::number(dFT[2]));
		ui->lineEdit_Tx->setText(QString::number(dFT[3]));
		ui->lineEdit_Ty->setText(QString::number(dFT[4]));
		ui->lineEdit_Tz->setText(QString::number(dFT[5]));


		/*ui->lineEdit_MotorXPosiition->setText(QString::number(unit.value(28)));
		ui->lineEdit_MotorYPosiition->setText(QString::number(unit.value(29)));
		ui->lineEdit_MotorZPosiition->setText(QString::number(unit.value(30)));
		ui->lineEdit_MotorRotatePosiition->setText(QString::number(unit.value(31)));
		ui->lineEdit_MotorPitchPosiition->setText(QString::number(unit.value(32)));
		ui->lineEdit_MotorInsertPosiition->setText(QString::number(unit.value(33)));


		ui->lineEdit_XPosiition->setText(QString::number(unit.value(34)));
		ui->lineEdit_YPosiition->setText(QString::number(unit.value(35)));
		ui->lineEdit_ZPosiition->setText(QString::number(unit.value(36)));
		ui->lineEdit_AlphaPosiition->setText(QString::number(unit.value(37)));
		ui->lineEdit_BetaPosiition->setText(QString::number(unit.value(38)));
		ui->lineEdit_GamaPosiition->setText(QString::number(unit.value(39)));

*/

	}
	else if (reply->error() == QModbusDevice::ProtocolError) {
		statusBar()->showMessage(tr("Read response error: %1 (Mobus exception: 0x%2)").
			arg(reply->errorString()).
			arg(reply->rawResult().exceptionCode(), -1, 16), 5000);//arg的第一个参数是要填充的数字，第二个参数为最小宽度，第三个参数为进制，
		//第四个参数为当原始数字长度不足最小宽度时用于填充的字符。
	}
	else {
		statusBar()->showMessage(tr("Read response error: %1 (code: 0x%2)").
			arg(reply->errorString()).
			arg(reply->error(), -1, 16), 5000);
	}

	reply->deleteLater();
}


QModbusDataUnit MainWindow::readRequest(int startAddress1) const
{
	const auto table = QModbusDataUnit::HoldingRegisters;

	int startAddress = startAddress1;
	//Q_ASSERT(startAddress >= 0 && startAddress < 10);

	// do not go beyond 10 entries

	//之后请改进，使得前几个寄存器只用于读，后几个寄存器只用于写？

	int numberOfEntries = 46;
	return QModbusDataUnit(table, startAddress, numberOfEntries);
}



QModbusDataUnit MainWindow::writeRequest(int startAddress) const
{
	const auto table = QModbusDataUnit::HoldingRegisters;

	int startAddress1 = startAddress;//读取起始地址，数据读取个数
	// Q_ASSERT(startAddress >= 0 && startAddress < 13);//测试用，为否则弹出提醒对话框
	int numberOfEntries = 40;//设置读取、写入寄存器个数
	return QModbusDataUnit(table, startAddress1, numberOfEntries);//发送的数据信息（数据类型 ，起始地址，个数）

}




//按键处理，槽函数
void MainWindow::on_Btn_Intial_clicked()
{
	m_holdingRegisters[0] = 101;
	m_holdingRegisters[1] = 1;//上电后寻零
	ui->Btn_Stop->setEnabled(true);
	ui->Btn_Start->setEnabled(false);
	ui->Btn_FindZero->setEnabled(false);

}


void MainWindow::on_Btn_Start_clicked()
{
	//ControlMode  点动0，摆位xyz1，摆位rcm2，主从cyz3，主从rcm进入眼4，主从rcm未进入眼5，RCM机构PVT运动6
	if (ui->comboBox_ControlMode->currentIndex() == 0)
	{
		Startjog = true;
		m_holdingRegisters[0] = 0;
		ui->groupBox->setEnabled(true);
	}
	else if (ui->comboBox_ControlMode->currentIndex() == 1)
	{
		StartImpedance = true;
		m_holdingRegisters[0] = 1;
	}
	else if (ui->comboBox_ControlMode->currentIndex() == 2)
	{
		StartImpedance = true;
		m_holdingRegisters[0] = 2;
	}
	else if (ui->comboBox_ControlMode->currentIndex() == 3)
	{
		m_holdingRegisters[0] = 3;
		m_holdingRegisters[1] = 0;//默认0为1:1比例
		StartMainHand = true;//开启主从控制标志
		initialize();
	}
	else if (ui->comboBox_ControlMode->currentIndex() == 4)
	{
		m_holdingRegisters[0] = 4;
		m_holdingRegisters[1] = 0;//默认0为1:1比例
		StartMainHand = true;//开启主从控制标志
		initialize();
	}
	else if (ui->comboBox_ControlMode->currentIndex() == 5)
	{
		m_holdingRegisters[0] = 5;
		m_holdingRegisters[1] = 0;//默认0为1:1比例
		StartMainHand = true;//开启主从控制标志
		initialize();
	}
	else if (ui->comboBox_ControlMode->currentIndex() == 6)
	{
		m_holdingRegisters[0] = 6;
		m_holdingRegisters[1] = 1;
		initialize();
	}

	if (ui->comboBox_ControlMode->currentIndex() == 3 || ui->comboBox_ControlMode->currentIndex() == 4 || ui->comboBox_ControlMode->currentIndex() == 5)
	{
		//当其为主从运动时才采集比例系数
		//ControlScale 0为1:1，1为2:1，2为3:1，3为5：1,4为10：1
		if (ui->comboBox_ControlScale->currentIndex() == 0)
		{
			m_holdingRegisters[1] = 0;
		}
		else if (ui->comboBox_ControlScale->currentIndex() == 1)
		{
			m_holdingRegisters[1] = 1;
		}
		else if (ui->comboBox_ControlScale->currentIndex() == 2)
		{
			m_holdingRegisters[1] = 2;
		}
		else if (ui->comboBox_ControlScale->currentIndex() == 3)
		{
			m_holdingRegisters[1] = 3;
		}
		else if (ui->comboBox_ControlScale->currentIndex() == 4)
		{
			m_holdingRegisters[1] = 4;
		}

	}
	ui->Btn_Start->setEnabled(false);
	ui->Btn_Stop->setEnabled(true);
	ui->Btn_FindZero->setEnabled(false);
	ui->Btn_Intial->setEnabled(false);

}

void MainWindow::on_comboBox_ControlScale_currentIndexChanged(int index)
{

	if (ui->comboBox_ControlMode->currentIndex() == 3 || ui->comboBox_ControlMode->currentIndex() == 4 || ui->comboBox_ControlMode->currentIndex() == 5)
	{
		//ControlScale 0为2:1，3为3:1，5为5:1，10为10：1,20为20：1
		if (ui->comboBox_ControlScale->currentIndex() == 0)
		{
			m_holdingRegisters[1] = 0;
		}
		else if (ui->comboBox_ControlScale->currentIndex() == 1)
		{
			m_holdingRegisters[1] = 3;
		}
		else if (ui->comboBox_ControlScale->currentIndex() == 2)
		{
			m_holdingRegisters[1] = 5;
		}
		else if (ui->comboBox_ControlScale->currentIndex() == 3)
		{
			m_holdingRegisters[1] = 10;
		}
		else if (ui->comboBox_ControlScale->currentIndex() == 4)
		{
			m_holdingRegisters[1] = 300;//yuanlai shi 20
		}

	}
}


void MainWindow::on_Btn_Stop_clicked()
{
	if (StartMainHand == true)
	{
		StartMainHand = false;

	}
	else if (Startjog == true)
	{
		Startjog = false;
		ui->groupBox->setEnabled(false);
	}
	else if (StartImpedance == true)
	{
		StartImpedance = false;
	}
	m_holdingRegisters[0] = 16;//退出当前模式设置
	m_holdingRegisters[1] = 0;//退出当前模式设置
	stop_flag = 0;
	ui->Btn_Start->setEnabled(true);
	ui->Btn_Stop->setEnabled(false);
	ui->Btn_FindZero->setEnabled(true);
	ui->Btn_Intial->setEnabled(true);
}
void MainWindow::on_Btn_Close_clicked()
{
	if (StartMainHand == true)
	{
		StartMainHand = false;

	}
	else if (StartImpedance == true)
	{

	}
	else if (Startjog == true)
	{
		ui->groupBox->setEnabled(false);
	}
	ui->Btn_Start->setEnabled(true);
	ui->Btn_Stop->setEnabled(false);
	ui->Btn_FindZero->setEnabled(true);
	ui->Btn_Intial->setEnabled(true);

	m_holdingRegisters[0] = 102;
	m_holdingRegisters[1] = 2;
}


void MainWindow::on_Btn_FindZero_clicked()
{
	m_holdingRegisters[0] = 100;
	m_holdingRegisters[1] = 0;
	ui->Btn_Intial->setEnabled(false);
	ui->Btn_Start->setEnabled(false);
	ui->Btn_Stop->setEnabled(true);
}


void MainWindow::on_Btn_AddX_clicked()
{
	m_holdingRegisters[6]++;

}

void MainWindow::on_Btn_SubtractX_clicked()
{
	m_holdingRegisters[6]--;

}

void MainWindow::on_Btn_AddY_clicked()
{
	m_holdingRegisters[7]++;

}

void MainWindow::on_Btn_SubtractY_clicked()
{
	m_holdingRegisters[7]--;

}

void MainWindow::on_Btn_AddZ_clicked()
{
	m_holdingRegisters[8]++;

}

void MainWindow::on_Btn_SubtractZ_clicked()
{
	m_holdingRegisters[8]--;
}



void MainWindow::on_Btn_AddRotate_clicked()
{
	m_holdingRegisters[9]++;
}


void MainWindow::on_Btn_SubtractRotate_clicked()
{
	m_holdingRegisters[9]--;

}

void MainWindow::on_Btn_AddPitch_clicked()
{
	m_holdingRegisters[10]++;
}

void MainWindow::on_Btn_SubtractPitch_clicked()
{
	m_holdingRegisters[10]--;

}

void MainWindow::on_Btn_AddInsert_clicked()
{
	m_holdingRegisters[11]++;

}

void MainWindow::on_Btn_SubtractInsert_clicked()
{
	m_holdingRegisters[11]--;

}


void MainWindow::on_actionSaveRealTimeData_triggered()
{
	if (ui->actionSaveRealTimeData->text() == "SaveRealTimeData")
	{
		if (isWrittened == true)
		{
			ui->actionSaveRealTimeData->setText("StopSaving");
			StartSave = true;
		}
		else
		{
			QMessageBox::warning(this, "file write", "还未读入状态，请先连接", QMessageBox::Yes);
			StartSave = false;
		}
	}
	else
	{
		ui->actionSaveRealTimeData->setText("SaveRealTimeData");
		StartSave = false;
	}

}





//脚踏开关测试，重写事件函数
//左脚踏板
void MainWindow::keyPressEvent(QKeyEvent* ev)
{
	//&& ev->modifiers() == (Qt::AltModifier | Qt::ControlModifier | Qt::ShiftModifier)
	if (ev->key() == Qt::Key_F7)
	{
		ui->lineEdit_FootSwitch_1->setText("1");
		return;
	}
	if (ev->key() == Qt::Key_F8)
	{
		ui->lineEdit_FootSwitch_2->setText("1");
		return;
	}

	QWidget::keyPressEvent(ev);
}

//右脚踏板
void MainWindow::keyReleaseEvent(QKeyEvent* ev)
{
	if (ev->key() == Qt::Key_F7)
	{
		ui->lineEdit_FootSwitch_1->setText("0");
		return;
	}
	if (ev->key() == Qt::Key_F8)
	{
		ui->lineEdit_FootSwitch_2->setText("0");
		return;
	}

	QWidget::keyReleaseEvent(ev);
}


void MainWindow::on_Btn_PI_clicked()
{
	m_pictrl = new PIctrl;
	m_pictrl->show();
}




