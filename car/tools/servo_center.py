#!/usr/bin/env python3
"""
servo_center.py - Adjust the CENTER angle of the steering servo (R2 Ackermann) so the car drives straight

!!! STOP the driver (Ackman_driver_R2 / bringup) first: only 1 program may open /dev/myserial.
!!! LIFT the car up or leave >= 2 m of free space in front.

Run (inside the container):  python3 /root/temp/servo_center.py [car_type] [speed] [distance]
    distance: m per test run, default 1.5 (e.g. 3.0 for a longer run)
    speed: m/s for test runs, default 0.15 (slow so the wheels don't slip); car always drives ~1.5 m
    car_type: car type number used by Ackman_driver_R2.py (see: grep -n "car_type" Ackman_driver_R2.py)

Commands:
    number (e.g. 88) -> set center angle TEMPORARILY (not saved)
    +  / -      -> increase / decrease by 1 deg
    r           -> drive straight [distance] m as a test
    s           -> SAVE current angle permanently to the board
    q           -> quit (car stops)
"""
import glob
import sys
import time

from Rosmaster_Lib import Rosmaster

NEED = ['set_akm_default_angle', 'set_car_motion']


def main():
    car_type = int(sys.argv[1]) if len(sys.argv) > 1 else None
    speed = float(sys.argv[2]) if len(sys.argv) > 2 else 0.15
    dist = float(sys.argv[3]) if len(sys.argv) > 3 else 1.5
    run_time = dist / speed
    missing = [m for m in NEED if not hasattr(Rosmaster, m)]
    if missing:
        print('Library is missing functions:', missing)
        print('Related functions available:',
              [m for m in dir(Rosmaster) if any(k in m.lower() for k in ('akm', 'angle', 'motion'))])
        return

    ids = glob.glob('/dev/serial/by-id/*1a86*')       # board port (CH340 chip), independent of ttyUSB0/1
    port = ids[0] if ids else '/dev/myserial'
    print(f'Board port: {port}')
    bot = Rosmaster(car_type=car_type or 1, com=port)
    if car_type is not None and hasattr(bot, 'set_car_type'):
        bot.set_car_type(car_type)
    if hasattr(bot, 'create_receive_threading'):
        bot.create_receive_threading()
    time.sleep(0.5)

    angle = 90
    if hasattr(bot, 'get_akm_default_angle'):
        try:
            got = bot.get_akm_default_angle()
            if got is not None and got >= 0:
                angle = int(got)
            print(f'Current center angle on board: {got}')
        except Exception as e:
            print('Could not read current angle:', e)
    print(f'Starting from angle {angle}. Car drifts RIGHT -> try changing 1-2 deg at a time, test with "r".')

    try:
        while True:
            cmd = input(f'[angle={angle}] enter number / + / - / r / s / q: ').strip().lower()
            if cmd == 'q':
                break
            if cmd in ('+', '-'):
                angle += 1 if cmd == '+' else -1
                bot.set_akm_default_angle(angle)
                print(f'Temporarily set {angle} deg')
            elif cmd.isdigit():
                a = int(cmd)
                if not 60 <= a <= 120:
                    print('Only 60..120 allowed')
                    continue
                angle = a
                bot.set_akm_default_angle(angle)
                print(f'Temporarily set {angle} deg')
            elif cmd == 'r':
                print(f'Driving straight {speed} m/s for {run_time:.1f} s (~{dist} m) ...')
                bot.set_car_motion(speed, 0, 0)
                time.sleep(run_time)
                bot.set_car_motion(0, 0, 0)
                print('Stopped. Measure the left/right drift.')
            elif cmd == 's':
                bot.set_akm_default_angle(angle, True)
                print(f'SAVED permanently: center angle = {angle}')
            else:
                print('Invalid command')
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        bot.set_car_motion(0, 0, 0)
        print('\nCar stopped.')


if __name__ == '__main__':
    main()