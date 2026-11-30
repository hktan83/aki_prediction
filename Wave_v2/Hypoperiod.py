#! /usr/bin/python3

"""
This module defines two classes to keep track of hypotensive periods in a
waveform sequence. Period represents a section of the waveform data that is either
entirely under or entirely above the MAP threshold. Hypoperiods keeps all Period
objects for one WaveList from one patient.

This is file is mainly used for import from other python scripts, but you can
run this script as a standalone program also:

Hypoperiod.py [--fill__gaps] <file.pkl> <MAP threshold in mmHg> [plot]

It will then assume a pkl-file containing a single WaveList, analyze its
hypotensive periods and then print data about all periods, including some
statistics. Optionally, it can plot all hypotensive periods for further data
quality inspections.
"""

from datetime import datetime, timedelta
import sys, pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


class Period:
    """
    Represents a period of the ABP waveform sequence that is entirely either
    above or below a MAP threshold. The object also keeps the calculated MAP
    values.
    """

    def __init__(self, above: bool, start: datetime, length: timedelta):
        self.above = above
        self.start = start
        self.length = length

    def __repr__(self):
        return "%s start %s len %s" % (repr(self.above), repr(self.start), repr(self.length))

    def __eq__(self, x):
        return self.start == x.start

    def __lt__(self, x):
        return self.start < x.start

    def __ge__(self, x):
        return not self.__lt__(x)

    def merge(self, a, b):
        """
        Merge three consequtive Periods. a is the first Period, b is the last
        Period and self is the one in the middle.
        """
        self.start = min(self.start, a.start, b.start)
        self.length += (a.length + b.length)


class Hypoperiods:
    """
    Keeps all the periods of hypotension, no hypotension with respect to one
    patient. Contains a list of Period where every second period is above the
    MAPthr and every other period is below (i.e., a hypotensive period).
    
    The Hypoperiods object is created from a single WaveList and given the MAP
    threshold to be used. The WaveList must contain the MAP values.
    """

    def __init__(self, waves=None, MAPthr=None, t_initial=None):
        self.periods = []
        self.MAPthr = MAPthr
        self.samplePeriod = None
        self.t0_w1 = t_initial

        if not waves:
            return

        for ws in waves.get_FilledMAPs().wl:
            if ws.size() > 0:
                self.samplePeriod = ws.samplePeriod
                self._calculate_periods(ws.MAP, ws.timestamp)

        #self.fill_short_gaps()
        #self.clean_periods()
        

    def _calculate_periods(self, MAP, t0: datetime, plot=False):
        """
        Convert a sequence of samples to a list of periods and store them in
        the object's periods list.
        """
        last_crossing = 0
        above = MAP[0] >= self.MAPthr

        if self.samplePeriod is None:
            raise ValueError("samplePeriod not set")
        
        if plot:
            if plot and self.t0_w1 is None:
                raise ValueError("t_initial not set")

            X = np.array(range(len(MAP))) * 8 / 1000 + (t0 - self.t0_w1).total_seconds()
            p1 = plt.plot(X, MAP)
            p1 = plt.axhline(y=65, color='black')
            # plt.show()

        for i, y in enumerate(MAP):
            if y < self.MAPthr:
                if above:
                    #print("found hypotension: %f" % y)
                    self.periods.append(Period(True,
                                               t0 + timedelta(seconds=self.samplePeriod / 1000.0 * last_crossing),
                                               timedelta(seconds=self.samplePeriod / 1000.0 * (i - last_crossing + 1))))
                    #print(repr(periods[-1]))
                    above = False
                    last_crossing = i + 1
                    if plot:
                        p1 = plt.axvline(x=i * 8 / 1000 + (t0 - self.t0_w1).total_seconds(), color='red',
                                         linestyle='dotted', label="high hipo limit")

            else:
                if not above:
                    #print("stop hypotension len=%d ms" % ((i-last_crossing)*8))
                    self.periods.append(Period(False,
                                               t0 + timedelta(seconds=self.samplePeriod / 1000.0 * last_crossing),
                                               timedelta(seconds=self.samplePeriod / 1000.0 * (i - last_crossing + 1))))
                    #print(repr(periods[-1]))
                    above = True
                    last_crossing = i + 1
                    if plot:
                        p1 = plt.axvline(x=i * 8 / 1000 + (t0 - self.t0_w1).total_seconds(), color='green',
                                         linestyle='dotted', label="low hipo limit")

        self.periods.append(Period(above,
                                   t0 + timedelta(seconds=self.samplePeriod / 1000.0 * last_crossing),
                                   timedelta(seconds=self.samplePeriod / 1000.0 * (len(MAP) - last_crossing))))

        if plot:
            p1 = plt.axvline(x=i * 8 / 1000 + (t0 - self.t0_w1).total_seconds(), color='red', linestyle='dotted',
                             label="high hipo limit")
            p1 = plt.xlabel('time [sec]')
            p1 = plt.ylabel('Arterial blood pressure')
            # plt.legend(loc="upper left") #Try to fix this
            plt.show()


    def get_hypotensive_periods(self, min_length=60000):
        """
        Return a list of Period objects containing all the hypotensive periods
        matching both the MAP threshold criteria and the minimum length.
        
        min_length is the minimum length of a hypotensive period in milliseconds.
        """
        min_length = timedelta(milliseconds=min_length)

        return list(filter(lambda x: not x.above and x.length >= min_length,
                           self.periods))

    
    def slice(self, start: datetime, stop: datetime):
        """
        Remove data outside the time interval [start, stop]. start and stop
        are datetime objects.
        """
        i=0
        while i < len(self.periods):
            st = self.periods[i].start
            sp = st + self.periods[i].length

            if st > stop or sp <= start:
                del self.periods[i]
            else:
                i += 1


    def clean_periods(self, min_length=8000):
        """
        Ignore short periods above the MAP threshold by merging the
        hypotension period before and after.
        
        min_length contains the length in milliseconds to consider short.
        """
        min_length = timedelta(milliseconds=min_length)
        raise NotImplementedError
        i = 1
        while i < (len(self.periods) - 1):
            # First check so all periods are consequetive
            gap = abs(self.periods[i].start - (self.periods[i-1].start + self.periods[i-1].length))
            gap += abs(self.periods[i+1].start - (self.periods[i].start + self.periods[i].length))
            if gap > timedelta(seconds=0):
                i += 1
                continue

            if self.periods[i].above and self.periods[i].length < min_length:
                #print("Remove short above period %d" % len(periods[i]))
                self.periods[i].merge(self.periods[i - 1], self.periods[i + 1])
                self.periods[i].above = False
                del self.periods[i + 1]
                del self.periods[i - 1]
            else:
                i += 1


    def fill_short_gaps(self, gap_length=15):
        """
        Merge periods that are on the same side of the threshold
        and are separeted by short gaps. The tolerant length of gaps is
        specified with gap_length in seconds.
        """
        gap_length = timedelta(seconds=gap_length)

        i = 0
        while i < (len(self.periods) - 1):
            if self.periods[i].above == self.periods[i + 1].above:
                gap = (self.periods[i + 1].start
                       - (self.periods[i].start + self.periods[i].length))

                if gap < gap_length:
                    new_period = Period(self.periods[i].above,
                                        self.periods[i].start + self.periods[i].length,
                                        gap)

                    self.periods[i].merge(new_period, self.periods[i + 1])

                    # periods[i].merge2(new_period, periods[i+1])
                    del self.periods[i + 1]
                else:
                    i += 1
            else:
                i += 1


    def contains_hypo_event(self, start: datetime, stop: datetime) -> bool:
        """
        Returns True if allperiods contains a hypotensive period
        between start and stop. Otherwise return False.
        """
        for p in self.get_hypotensive_periods():  # This returns a list of hypotension events (false, time start, length)
            periodStop = p.start + p.length

            if (p.start <= start) and (start <= periodStop):
                return True
            elif (p.start <= stop) and (stop < periodStop):
                return True
            elif (start < p.start) and (periodStop < stop):
                return True

        return False


    def time_to_next_hypo_event(self, now: datetime) -> timedelta|None:
        """
        Returns the time to the next hypotensive event after now.
        If no event is found, return None. If in the middle of a
        hypotensive event, return 0.
        """
        for p in self.get_hypotensive_periods():
            if now > p.start and now < p.start + p.length:
                return timedelta(seconds=0)
            if p.start > now:
                return p.start - now

        return None
    

    def indexes_hypo_event(self, start, stop):
        """
        Returns index where hipo/hiper event occurs between
        the start and stop time.
        """

        indexes = []
        for p in self.get_hypotensive_periods():
            periodStop = p.start + p.length

            if (p.start <= start) and (start <= periodStop):
                s1 = 0
                s2 = (periodStop - start).total_seconds() / 8 * 1000 if periodStop < stop else (stop - start).total_seconds() * 1000 / 8  # time divided by sample period to know the number of samples
                s1, s2 = int(s1), int(s2)
                indexes.append(s1)
                indexes.append(s2)


            elif (p.start <= stop) and (stop < periodStop):
                s1 = 0 if p.start < start else ((p.start - start).total_seconds()) * 1000 / 8
                s2 = (stop - start).total_seconds() * 1000 / 8
                s1, s2 = int(s1), int(s2)
                indexes.append(s1)
                indexes.append(s2)


            elif (start < p.start) and (periodStop < stop):
                s1 = (p.start - start).total_seconds() * 1000 / 8
                s2 = (periodStop - start).total_seconds() * 1000 / 8
                s1, s2 = int(s1), int(s2)
                indexes.append(s1)
                indexes.append(s2)

        return indexes


    def print_periods(self, file=sys.stdout) -> None:
        """
        Print information about all hypotensive periods in the object.
        """
        ps = self.get_hypotensive_periods()

        print("total hypotension time: %4.2f minutes" %
              (sum(map(lambda p: p.length.total_seconds(), ps)) / 60.0,),
              file=file)

        for p in ps:
            plength = p.length * self.samplePeriod / 60000.0
            print("length %7.3f minutes start %s" %
                  (p.length.total_seconds() / 60.0, str(p.start)),
                  file=file)


    def plot_periods(self, waves, fs, id_patient = None):
        """
        Plot hipoperiods of a specific wave sequence
        """
        # 1. Look for initial and final time in the wave
        period = 0
        for i in range(len(waves.wl)):
            t_ini = waves.wl[i].timestamp
            t_final = t_ini + waves.wl[i].period()

            # 2. Check if there is an hypotension event and return the indexes where the event is happening
            colors = self.indexes_hypo_event(t_ini, t_final)
            if colors:
                fig, ax = plt.subplots(1, 2)
                Y = waves.wl[i].MAP
                Y_real = waves.wl[i].values
                X = np.array(range(len(Y))) * 8 / 1000.0 + (t_ini - self.t0_w1).total_seconds()

                ax[0].plot(X, Y)
                ax[1].plot(X, Y_real, '-b')
                ax[1].set_xlabel('time [sec]')
                ax[1].set_ylabel('AP')
                # fig.show()

                for i, element in enumerate(colors):
                    ax[0].axvline(x=element * 1 / fs + (t_ini - self.t0_w1).total_seconds(), color='red',
                                  linestyle='dotted')

                ax[0].axhline(y=65, color='black', linestyle='solid')
                ax[0].set_xlabel('time [sec]')
                ax[0].set_ylabel('MAP')

                fig.suptitle('Hipoperiod analysis patient ' + str(id_patient))
                fig.tight_layout()
                fig.show()
                print('finish')


    def plot_all_periods(self, waves):
        """
        Plot all waves with gap separation together with
        MAP value. Hypoperiods are marked with a red line.
        """
        #Plot waves with gaps.
        for w in waves.wl:
            w.real_values()
            start = pd.Timestamp(w.timestamp)
            end = pd.Timestamp(start + w.period())

            t = np.linspace(start.value, end.value, len(w))
            t = pd.to_datetime(t)
            
            line1 = plt.plot(t,w.real_values(), color='b')
            line2 = plt.plot(t,w.MAP, color='k',linewidth=3.5)
            line3 = plt.plot([t[0],t[-1]], [self.MAPthr, self.MAPthr], '--g')
        
        # Mark hypoperiods with red line.
        for p in self.get_hypotensive_periods():
            line4 = plt.plot([p.start,p.start+p.length], [self.MAPthr, self.MAPthr], 'r', linewidth=2.5)

        plt.ylabel("ABP [mmHg]",fontsize=18)
        plt.xlabel("Time",fontsize=18)
        plt.legend([line1[0], line2[0], line3[0], line4[0]],
                    ["ABP","MAP","MAP Threshold", "Hypoperiod" ],
                    fontsize=14)
        plt.xticks(fontsize=14)
        plt.yticks(fontsize=14)
        plt.gcf().autofmt_xdate()
        plt.show()


    def save(self, filename=None):
        """
        Save the Hypoperiods to file. If no filename is provided, return the
        data structure to be saved.
        """
        ds = list(map(lambda p: (p.above, p.start, p.length), self.periods))
        ds = [ds, self.MAPthr, self.samplePeriod]
        if not filename:
            return ds

        f = open(filename, 'wb')
        pickle.dump(ds, f)
        f.close()


    def load(self, filename):
        """
        Load the Hypoperiods from file. If no filename is provided, assume it
        is a data structure to be loaded instead.
        """
        if type(filename) is str:
            import pickle
            f = open(filename, 'rb')
            ds = pickle.load(f)
            f.close()
        else:
            ds = filename

        self.MAPthr = ds[1]
        self.samplePeriod = ds[2]
        for p in ds[0]:
            self.periods.append(Period(p[0], p[1], p[2]))