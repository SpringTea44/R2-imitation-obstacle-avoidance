#!/usr/bin/env python3
"""
wheel_check.py - Compare the speeds of the 2 rear wheels using ENCODERS (pulse count of each motor)

!!! STOP the driver / bringup first (only 1 program may open /dev/myserial).
!!! Run 1: LIFT the car (wheels off the ground). Run 2: put it on the floor, >= 2 m free in front.

Run (inside the container):  python3 /root/temp/wheel_check.py [car_type] [speed] [seconds]
    e.g.: python3 /root/temp/wheel_check.py 5 0.2 6
Board port: auto-detects /dev/serial/by-id/*1a86* (the board's CH340 chip), independent of ttyUSB0/1.
"""
import glob
import sys
import time

from Rosmaster_Lib import Rosmaster


def main():
    car_type = int(sys.argv[1]) if len(sys.argv) > 1 else None
    speed = float(sys.argv[2]) if len(sys.argv) > 2 else 0.2
    secs = float(sys.argv[3]) if len(sys.argv) > 3 else 6.0

    for m in ('get_motor_encoder', 'set_car_motion'):
        if not hasattr(Rosmaster, m):
            print('Library is missing function', m, '- available functions:',
                  [x for x in dir(Rosmaster) if 'encoder' in x.lower() or 'motor' in x.lower()])
            return

    ids = glob.glob('/dev/serial/by-id/*1a86*')
    port = ids[0] if ids else '/dev/myserial'
    print(f'Board port: {port}')
    bot = Rosmaster(car_type=car_type or 1, com=port)
    if car_type is not None and hasattr(bot, 'set_car_type'):
        bot.set_car_type(car_type)
    if hasattr(bot, 'create_receive_threading'):
        bot.create_receive_threading()
    time.sleep(1.0)

    try:
        e0 = list(bot.get_motor_encoder())
        print(f'Initial encoders: {e0}')
        print(f'Driving straight {speed} m/s for {secs} s ...')
        bot.set_car_motion(speed, 0, 0)
        t0 = time.time()
        while time.time() - t0 < secs:
            time.sleep(1.0)
            e = list(bot.get_motor_encoder())
            print('  counted:', [e[i] - e0[i] for i in range(len(e))])
        bot.set_car_motion(0, 0, 0)
        time.sleep(0.5)
        e1 = list(bot.get_motor_encoder())
    finally:
        bot.set_car_motion(0, 0, 0)

    d = [e1[i] - e0[i] for i in range(len(e1))]
    print('\n===== RESULT =====')
    for i, v in enumerate(d):
        print(f'Motor {i + 1}: {v:+d} pulses')
    moving = [(i, v) for i, v in enumerate(d) if abs(v) > 50]
    if len(moving) >= 2:
        (ia, a), (ib, b) = moving[0], moving[1]
        diff = (abs(a) - abs(b)) / max(abs(a), abs(b)) * 100
        print(f'\nMotor {ia + 1} vs Motor {ib + 1}: difference {diff:+.1f}%')
        print('  < 2%  : both wheels match (any drift is due to servo / floor)')
        print('  > 2%  : 1 wheel turns slower -> car drifts toward the SLOWER wheel')
    else:
        print('Did not see 2 motors running - check car_type / motor power')


if __name__ == '__main__':
    main()