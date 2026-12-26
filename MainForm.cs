using System;
using System.Collections.Generic;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.IO.Ports;
using System.Threading;
using System.Windows.Forms;

namespace PC_to_Arduino
{
    public partial class MainForm : Form
    {
        static SerialPort _serialPort;
        int currentCommand = 0;
        struct MyData
        {
            public Int16 L1;
            public Int16 L2;
            public Int16 L3;
            public Int16 L4;

            public Int16 S1;
            public Int16 S2;
            public Int16 S3;
            public Int16 S4;

            public Int16 R1;
            public Int16 R2;
            public Int16 R3;
            public Int16 R4;
        }

        MyData _dataStruct;


        // =====================================================
        // MAP SETTINGS
        // =====================================================

        const int MAP_SIZE = 40;
        const int MAP_SIZE_MM = 10000;
        const int CELL_SIZE_MM = 250;
        const int RELIABLE_RANGE_MM = 2000;


        // -1 = UNKNOWN
        //  0 = FREE
        //  1 = OBSTACLE

        int[,] map = new int[MAP_SIZE, MAP_SIZE];

        // Start bottom-center

        double robotXmm = 3000.0;
        double robotYmm = 300.0;


        // 0   = North
        // 90  = East
        // 180 = South
        // 270 = West

        double robotAngleDeg = 0.0;

        const double PULSES_PER_250MM = 165.0;
        const double TURN_PULSES_90 = 110.0;


        // Ignore crazy packet values

        const double MAX_PULSES_PER_PACKET = 50.0;

        double turnStartAngle = 0.0;
        double turnProgressPulses = 0.0;
        int previousRobotState = 0;

        int lastFrontObstacleRow = -1;
        int lastFrontObstacleCol = -1;

        int lastLeftObstacleRow = -1;
        int lastLeftObstacleCol = -1;

        List<PointF> robotPath = new List<PointF>();


        long totalLeftPulses = 0;
        long totalRightPulses = 0;

        class SmoothPanel : Panel
        {
            public SmoothPanel()
            {
                this.DoubleBuffered = true;
                this.ResizeRedraw = true;
            }
        }

        SmoothPanel mapPanel;


        public MainForm()
        {
            InitializeComponent();


            this.Text =
                "Encoder Robot Mapping";


            this.ClientSize =
                new Size(1100, 700);

            textBox1.Location =
                new Point(700, 40);

            textBox1.Size =
                new Size(360, 330);

            textBox1.Multiline = true;

            textBox1.ReadOnly = true;

            textBox1.Font =
                new Font(
                    "Consolas",
                    10
                );


            button1.Text = "START";
            button1.Location = new Point(700, 390);
            button1.Size = new Size(110, 40);

            button2.Text = "STOP";
            button2.Location = new Point(830, 390);
            button2.Size = new Size(110, 40);

            hScrollBar1.Visible = false;


            // Update every 100 ms

            timer1.Interval = 100;

            ClearMap();

            MarkRobotCellFree();

            robotPath.Add(
                new PointF(
                    (float)robotXmm,
                    (float)robotYmm
                )
            );


            CreateMapPanel();

            _serialPort =
                new SerialPort();


            _serialPort.PortName =
                "COM3";


            _serialPort.BaudRate =
                115200;


            _serialPort.DtrEnable =
                true;


            _serialPort.RtsEnable =
                true;


            _serialPort.Open();


            Thread.Sleep(2000);


            _serialPort.DiscardInBuffer();

            _serialPort.DiscardOutBuffer();
        }


        void ClearMap()
        {
            for (
                int row = 0;
                row < MAP_SIZE;
                row++
                )
            {
                for (
                    int col = 0;
                    col < MAP_SIZE;
                    col++
                    )
                {
                    map[row, col] = -1;
                }
            }
        }


        void CreateMapPanel()
        {
            mapPanel =
                new SmoothPanel();


            mapPanel.Location =
                new Point(20, 20);


            mapPanel.Size =
                new Size(650, 650);


            mapPanel.BorderStyle =
                BorderStyle.FixedSingle;


            mapPanel.BackColor =
                Color.LightGray;


            mapPanel.Paint +=
                new PaintEventHandler(
                    MapPanelPaint
                );


            this.Controls.Add(
                mapPanel
            );
        }


        void PutInt16(
            byte[] buffer,
            int position,
            Int16 value)
        {
            buffer[position] =
                (byte)
                (
                    value &
                    0xFF
                );


            buffer[position + 1] =
                (byte)
                (
                    (
                        value >>
                        8
                    )
                    &
                    0xFF
                );
        }


        Int16 ReadInt16()
        {
            int lowByte =
                _serialPort.ReadByte();


            int highByte =
                _serialPort.ReadByte();


            UInt16 unsignedValue =
                (UInt16)
                (
                    lowByte |
                    (
                        highByte <<
                        8
                    )
                );


            return unchecked(
                (Int16)
                unsignedValue
            );
        }

        void SendData()
        {
            byte[] buffer =
                new byte[24];


            PutInt16(
                buffer,
                0,
                _dataStruct.L1
            );


            PutInt16(
                buffer,
                2,
                _dataStruct.L2
            );


            PutInt16(
                buffer,
                4,
                _dataStruct.L3
            );


            PutInt16(
                buffer,
                6,
                _dataStruct.L4
            );


            PutInt16(
                buffer,
                8,
                _dataStruct.S1
            );


            PutInt16(
                buffer,
                10,
                _dataStruct.S2
            );


            PutInt16(
                buffer,
                12,
                _dataStruct.S3
            );


            PutInt16(
                buffer,
                14,
                _dataStruct.S4
            );


            PutInt16(
                buffer,
                16,
                _dataStruct.R1
            );


            PutInt16(
                buffer,
                18,
                _dataStruct.R2
            );


            PutInt16(
                buffer,
                20,
                _dataStruct.R3
            );


            PutInt16(
                buffer,
                22,
                _dataStruct.R4
            );


            _serialPort.Write(
                buffer,
                0,
                buffer.Length
            );
        }


        void ReceiveData()
        {
            _dataStruct.L1 =
                ReadInt16();

            _dataStruct.L2 =
                ReadInt16();

            _dataStruct.L3 =
                ReadInt16();

            _dataStruct.L4 =
                ReadInt16();


            _dataStruct.S1 =
                ReadInt16();

            _dataStruct.S2 =
                ReadInt16();

            _dataStruct.S3 =
                ReadInt16();

            _dataStruct.S4 =
                ReadInt16();


            _dataStruct.R1 =
                ReadInt16();

            _dataStruct.R2 =
                ReadInt16();

            _dataStruct.R3 =
                ReadInt16();

            _dataStruct.R4 =
                ReadInt16();
        }


        double NormalizeAngle(
            double angle)
        {
            while (
                angle >= 360.0
                )
            {
                angle -= 360.0;
            }


            while (
                angle < 0.0
                )
            {
                angle += 360.0;
            }


            return angle;
        }


        void UpdateRobotPose()
        {
            int state =
                _dataStruct.S1;


            double leftPulses =
                Math.Abs(
                    (double)
                    _dataStruct.L3
                );


            double rightPulses =
                Math.Abs(
                    (double)
                    _dataStruct.L4
                );

            // Ignore crazy packet

            if (
                leftPulses >
                MAX_PULSES_PER_PACKET
               )
            {
                leftPulses = 0;
            }


            if (
                rightPulses >
                MAX_PULSES_PER_PACKET
               )
            {
                rightPulses = 0;
            }


            // Robot stopped

            if (
                state == 0
               )
            {
                previousRobotState = 0;

                MarkRobotCellFree();

                return;
            }


            totalLeftPulses +=
                (long)
                leftPulses;


            totalRightPulses +=
                (long)
                rightPulses;


            double averagePulses =
                (
                    leftPulses +
                    rightPulses
                )
                /
                2.0;

            // TURNING RIGHT
            if (state == 2) {
                if (previousRobotState != 2) {
                    turnStartAngle = robotAngleDeg;
                    turnProgressPulses = 0;
                }

                turnProgressPulses += averagePulses;
                double fraction = turnProgressPulses/TURN_PULSES_90;

                if (fraction > 1.0) {
                    fraction = 1.0;
                }

                robotAngleDeg = NormalizeAngle(turnStartAngle + 90.0 * fraction);
            } 

            // TURNING LEFT
            else if (state == 3) {
            	if (previousRobotState != 3) {
                    turnStartAngle = robotAngleDeg;
                    turnProgressPulses = 0;
                }

                turnProgressPulses += averagePulses;
                double fraction = turnProgressPulses/TURN_PULSES_90;

                if (fraction > 1.0) {
                    fraction = 1.0;
                }

                robotAngleDeg = NormalizeAngle(turnStartAngle - 90.0 * fraction);
            }


            else if (
                state == 1
                )
            {
                // Just finished turning

                if (
                    previousRobotState == 2
                   )
                {
                    robotAngleDeg =
                        NormalizeAngle(
                            turnStartAngle +
                            90.0
                        );
                }

                else if (
                    previousRobotState == 3
                   )
                {
                    robotAngleDeg =
                        NormalizeAngle(
                            turnStartAngle -
                            90.0
                        );
                }


                if (
                    averagePulses >
                    0.0
                   )
                {
                    double mmPerPulse =
                        250.0 /
                        PULSES_PER_250MM;


                    double distanceMm =
                        averagePulses *
                        mmPerPulse;

                    double radians =
                        robotAngleDeg *
                        Math.PI /
                        180.0;


                    robotXmm +=
                        distanceMm *
                        Math.Sin(
                            radians
                        );


                    robotYmm +=
                        distanceMm *
                        Math.Cos(
                            radians
                        );


                    // Keep inside map

                    if (
                        robotXmm < 0
                       )
                    {
                        robotXmm = 0;
                    }


                    if (
                        robotXmm >
                        MAP_SIZE_MM - 1
                       )
                    {
                        robotXmm =
                            MAP_SIZE_MM - 1;
                    }


                    if (
                        robotYmm < 0
                       )
                    {
                        robotYmm = 0;
                    }


                    if (
                        robotYmm >
                        MAP_SIZE_MM - 1
                       )
                    {
                        robotYmm =
                            MAP_SIZE_MM - 1;
                    }


                    robotPath.Add(
                        new PointF(
                            (float)
                            robotXmm,

                            (float)
                            robotYmm
                        )
                    );


                    if (
                        robotPath.Count >
                        3000
                       )
                    {
                        robotPath.RemoveAt(
                            0
                        );
                    }
                }
            }


            previousRobotState =
                state;


            MarkRobotCellFree();
        }

        bool WorldToCell(
            double xMm,
            double yMm,
            out int row,
            out int col)
        {
            col =
                (int)
                (
                    xMm /
                    CELL_SIZE_MM
                );


            int rowFromBottom =
                (int)
                (
                    yMm /
                    CELL_SIZE_MM
                );


            row =
                MAP_SIZE -
                1 -
                rowFromBottom;


            return
                row >= 0
                &&
                row < MAP_SIZE
                &&
                col >= 0
                &&
                col < MAP_SIZE;
        }

        void SetWorldCell(
            double xMm,
            double yMm,
            int value)
        {
            int row;
            int col;


            if (
                WorldToCell(
                    xMm,
                    yMm,
                    out row,
                    out col
                )
               )
            {
                map[row, col] =
                    value;
            }
        }


        void ClearOldObstacle(
            ref int oldRow,
            ref int oldCol)
        {
            if (
                oldRow >= 0
                &&
                oldRow < MAP_SIZE
                &&
                oldCol >= 0
                &&
                oldCol < MAP_SIZE
               )
            {
                if (
                    map[
                        oldRow,
                        oldCol
                       ] ==
                    1
                   )
                {
                    // Previously detected obstacle location
                    // becomes free when sensor updates.

                    map[
                        oldRow,
                        oldCol
                       ] =
                        0;
                }
            }


            oldRow = -1;

            oldCol = -1;
        }

        void MarkRobotCellFree()
        {
            SetWorldCell(
                robotXmm,
                robotYmm,
                0
            );
        }


        void UpdateSensorRay(
            int distanceMm,
            int sensorValid,
            double sensorAngleDeg,
            ref int previousObstacleRow,
            ref int previousObstacleCol)
        {
            // Clear previous current-obstacle marker.

            ClearOldObstacle(
                ref previousObstacleRow,
                ref previousObstacleCol
            );


            // Sensor invalid

            if (
                sensorValid != 1
                ||
                distanceMm <= 0
               )
            {
                return;
            }


            double radians =
                sensorAngleDeg *
                Math.PI /
                180.0;

            if (
                distanceMm >
                RELIABLE_RANGE_MM
               )
            {
                for (
                    double d = 75.0;
                    d <= RELIABLE_RANGE_MM;
                    d += 75.0
                    )
                {
                    double x =
                        robotXmm +
                        d *
                        Math.Sin(
                            radians
                        );


                    double y =
                        robotYmm +
                        d *
                        Math.Cos(
                            radians
                        );


                    SetWorldCell(
                        x,
                        y,
                        0
                    );
                }


                return;
            }


            double freeUntil =
                distanceMm -
                CELL_SIZE_MM /
                2.0;


            if (
                freeUntil < 0
               )
            {
                freeUntil = 0;
            }

            for (
                double d = 75.0;
                d <= freeUntil;
                d += 75.0
                )
            {
                double x =
                    robotXmm +
                    d *
                    Math.Sin(
                        radians
                    );


                double y =
                    robotYmm +
                    d *
                    Math.Cos(
                        radians
                    );


                SetWorldCell(
                    x,
                    y,
                    0
                );
            }

            double obstacleX =
                robotXmm +
                distanceMm *
                Math.Sin(
                    radians
                );


            double obstacleY =
                robotYmm +
                distanceMm *
                Math.Cos(
                    radians
                );


            int obstacleRow;
            int obstacleCol;


            if (
                WorldToCell(
                    obstacleX,
                    obstacleY,
                    out obstacleRow,
                    out obstacleCol
                )
               )
            {
                map[
                    obstacleRow,
                    obstacleCol
                   ] =
                    1;


                previousObstacleRow =
                    obstacleRow;


                previousObstacleCol =
                    obstacleCol;
            }
        }


        void UpdateMapFromSensors()
        {

            UpdateSensorRay(
                _dataStruct.L1,
                _dataStruct.S3,
                robotAngleDeg,

                ref lastFrontObstacleRow,
                ref lastFrontObstacleCol
            );


            UpdateSensorRay(
                _dataStruct.L2,
                _dataStruct.S4,

                NormalizeAngle(
                    robotAngleDeg -
                    90.0
                ),

                ref lastLeftObstacleRow,
                ref lastLeftObstacleCol
            );
        }

        PointF WorldToScreen(
            double xMm,
            double yMm)
        {
            float x =
                (float)
                (
                    xMm /
                    MAP_SIZE_MM *
                    mapPanel.ClientSize.Width
                );


            float y =
                (float)
                (
                    mapPanel.ClientSize.Height
                    -
                    yMm /
                    MAP_SIZE_MM *
                    mapPanel.ClientSize.Height
                );


            return
                new PointF(
                    x,
                    y
                );
        }


        void DrawSensorRay(
            Graphics g,
            int distanceMm,
            int sensorValid,
            double angleDeg,
            Pen pen)
        {
            if (
                sensorValid != 1
                ||
                distanceMm <= 0
               )
            {
                return;
            }


            // Never display farther than reliable 2 m.

            double shownDistance =
                Math.Min(
                    distanceMm,
                    RELIABLE_RANGE_MM
                );


            double radians =
                angleDeg *
                Math.PI /
                180.0;


            double endX =
                robotXmm +
                shownDistance *
                Math.Sin(
                    radians
                );


            double endY =
                robotYmm +
                shownDistance *
                Math.Cos(
                    radians
                );


            PointF start =
                WorldToScreen(
                    robotXmm,
                    robotYmm
                );


            PointF end =
                WorldToScreen(
                    endX,
                    endY
                );


            g.DrawLine(
                pen,
                start,
                end
            );
        }

        void MapPanelPaint(
    object sender,
    PaintEventArgs e)
{
    Graphics g =
        e.Graphics;

    g.SmoothingMode =
        SmoothingMode.AntiAlias;


    float cellWidth =
        mapPanel.ClientSize.Width /
        (float)MAP_SIZE;


    float cellHeight =
        mapPanel.ClientSize.Height /
        (float)MAP_SIZE;


    // Small font because 40 x 40 cells
    using (
        Font mapFont =
            new Font(
                "Arial",
                6.0f,
                FontStyle.Regular
            )
        )
    {
        StringFormat format =
            new StringFormat();

        format.Alignment =
            StringAlignment.Center;

        format.LineAlignment =
            StringAlignment.Center;

        for (
            int row = 0;
            row < MAP_SIZE;
            row++
            )
        {
            for (
                int col = 0;
                col < MAP_SIZE;
                col++
                )
            {
                RectangleF rect =
                    new RectangleF(
                        col * cellWidth,
                        row * cellHeight,
                        cellWidth,
                        cellHeight
                    );


                Brush backgroundBrush;

                Brush textBrush;

                if (
                    map[row, col] == 1
                   )
                {
                    backgroundBrush =
                        Brushes.IndianRed;

                    textBrush =
                        Brushes.White;
                }

                else if (
                    map[row, col] == 0
                    )
                {
                    backgroundBrush =
                        Brushes.White;

                    textBrush =
                        Brushes.Black;
                }


                else
                {
                    backgroundBrush =
                        Brushes.LightGray;

                    textBrush =
                        Brushes.Black;
                }


                // Draw background

                g.FillRectangle(
                    backgroundBrush,
                    rect
                );


                // Draw cell border

                g.DrawRectangle(
                    Pens.Silver,
                    rect.X,
                    rect.Y,
                    rect.Width,
                    rect.Height
                );

                g.DrawString(
                    map[row, col].ToString(),
                    mapFont,
                    textBrush,
                    rect,
                    format
                );
            }
        }
    }

    if (
        robotPath.Count >= 2
       )
    {
        PointF[] pathPoints =
            new PointF[
                robotPath.Count
            ];


        for (
            int i = 0;
            i < robotPath.Count;
            i++
            )
        {
            pathPoints[i] =
                WorldToScreen(
                    robotPath[i].X,
                    robotPath[i].Y
                );
        }


        using (
            Pen pathPen =
                new Pen(
                    Color.RoyalBlue,
                    2.0f
                )
            )
        {
            g.DrawLines(
                pathPen,
                pathPoints
            );
        }
    }

    using (
        Pen frontPen =
            new Pen(
                Color.Green,
                2.0f
            )
        )

    using (
        Pen leftPen =
            new Pen(
                Color.DarkOrange,
                2.0f
            )
        )
    {
        frontPen.DashStyle =
            DashStyle.Dash;


        leftPen.DashStyle =
            DashStyle.Dash;


        // FRONT

        DrawSensorRay(
            g,
            _dataStruct.L1,
            _dataStruct.S3,
            robotAngleDeg,
            frontPen
        );


        // LEFT

        DrawSensorRay(
            g,
            _dataStruct.L2,
            _dataStruct.S4,

            NormalizeAngle(
                robotAngleDeg -
                90.0
            ),

            leftPen
        );
    }

    PointF center =
        WorldToScreen(
            robotXmm,
            robotYmm
        );


    double headingRadians =
        robotAngleDeg *
        Math.PI /
        180.0;


    float dirX =
        (float)
        Math.Sin(
            headingRadians
        );


    float dirY =
        (float)
        -
        Math.Cos(
            headingRadians
        );


    float rightX =
        -dirY;


    float rightY =
        dirX;


    float frontLength =
        14.0f;


    float backLength =
        9.0f;


    float halfWidth =
        8.0f;


    PointF front =
        new PointF(
            center.X +
            dirX *
            frontLength,

            center.Y +
            dirY *
            frontLength
        );


    PointF backLeft =
        new PointF(
            center.X -
            dirX *
            backLength -
            rightX *
            halfWidth,

            center.Y -
            dirY *
            backLength -
            rightY *
            halfWidth
        );


    PointF backRight =
        new PointF(
            center.X -
            dirX *
            backLength +
            rightX *
            halfWidth,

            center.Y -
            dirY *
            backLength +
            rightY *
            halfWidth
        );


    PointF[] robotTriangle =
        new PointF[]
        {
            front,
            backLeft,
            backRight
        };


    g.FillPolygon(
        Brushes.DodgerBlue,
        robotTriangle
    );


    g.DrawPolygon(
        Pens.Black,
        robotTriangle
    );
}

        string StateName(
            int state)
        {
            if (
                state == 1
               )
            {
                return "FORWARD";
            }


            if (
                state == 2
               )
            {
                return "TURNING RIGHT";
            }

        	if (
                state == 3
               )
            {
                return "TURNING LEFT";
            }


            return "STOPPED";
        }


        void UpdateStatusDisplay()
        {
            textBox1.Text =

                "COM3 @ 115200\r\n\r\n" +


                "Front: " +
                _dataStruct.L1 +
                " mm\r\n" +


                "Left:  " +
                _dataStruct.L2 +
                " mm\r\n" +


                "Front valid: " +
                _dataStruct.S3 +
                "   Left valid: " +
                _dataStruct.S4 +
                "\r\n\r\n" +


                "Left pulse delta:  " +
                _dataStruct.L3 +
                "\r\n" +


                "Right pulse delta: " +
                _dataStruct.L4 +
                "\r\n" +


                "Total left pulses:  " +
                totalLeftPulses +
                "\r\n" +


                "Total right pulses: " +
                totalRightPulses +
                "\r\n\r\n" +


                "X: " +
                robotXmm.ToString(
                    "0.0"
                ) +
                " mm\r\n" +


                "Y: " +
                robotYmm.ToString(
                    "0.0"
                ) +
                " mm\r\n" +


                "Heading: " +
                robotAngleDeg.ToString(
                    "0.0"
                ) +
                " deg\r\n\r\n" +


                "State: " +
                StateName(
                    _dataStruct.S1
                ) +
                "\r\n" +


                "Command: " +
                currentCommand +
                "\r\n\r\n" +


                "-1 = UNKNOWN\r\n" +
                " 0 = FREE\r\n" +
                " 1 = OBSTACLE";
        }


        void Timer1Tick(
            object sender,
            EventArgs e)
        {
            bool receivedPacket =
                false;


            while (
                _serialPort.BytesToRead >=
                24
                )
            {
                ReceiveData();


                UpdateRobotPose();


                UpdateMapFromSensors();


                receivedPacket =
                    true;
            }


            if (
                receivedPacket
               )
            {
                UpdateStatusDisplay();


                mapPanel.Invalidate();
            }


            // Send START / STOP

            _dataStruct.R1 =
                (Int16)
                currentCommand;


            SendData();
        }

        void Button1Click(
            object sender,
            EventArgs e)
        {
            currentCommand = 1;


            _dataStruct.R1 = 1;


            SendData();
        }


        void Button2Click(
            object sender,
            EventArgs e)
        {
            currentCommand = 0;


            _dataStruct.R1 = 0;


            SendData();
        }
    }
}
