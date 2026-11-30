"""
Helper files to handle wave form data from different sources.

A WaveList is a list of WaveSequence objects, where every WaveSequence
contains consecutive sample values without any gaps. The WaveSequence contains
the raw data and calibration parameters. They can be complemented with MAP data.

This is file is only used for import from other python scripts.
"""

from __future__ import annotations
from collections.abc import Callable
from typing import IO

from datetime import datetime,timedelta
import sys, copy, pickle
import numpy as np

from scipy.signal import sosfiltfilt


def convert_values(line:str) -> list[int]:
    """
    Takes a text line as input in the form of a large hex number representing
    raw wave data and converts to a list of numbers. We assume the numbers are
    unsigned 16-bit integers in little endian format.
    
    Expected input format is for instance "0x1650175016501650"
    """
    if line[:2] == "0x":
        line = line[2:]
    r = []
    
    if len(line) % 4 != 0:
        raise RuntimeError("Not valid string")
    for i in range(int(len(line)/4)):
        val = line[i*4:i*4+4]
        r.append(int(val[0:2], 16) + int(val[2:4], 16)*256)
    return r


class WaveSequence:
    """
    Represents a consecutive wave form without any gaps. It contains the raw
    wave form data together with meta data, such as the starting time as epoch
    time time stamp, the sample period in milliseconds, and calibration
    parameters.
    
    The raw data is stored in self.values and should be a numpy.array of the raw
    sample values.
    
    The MAP values can be calculated with the method calculate_MAP() and then
    stored in self.MAP as a numpy.array of the same shape as self.values. The MAP
    values are calculated over a single heart cycle using a peak detection
    function.
    """
    
    def __init__(self,
                 tm:datetime,
                 values:np.ndarray,
                 samplePeriod:int,
                 cbSL:float,
                 cbSU:float,
                 cbAL:float,
                 cbAU:float,
                 ch: str|None=None,
                 MAP:np.ndarray|None=None,
                 values_filtered:np.ndarray|None=None) -> None:
        self.timestamp:datetime = tm
        self.values = values
        self.samplePeriod = samplePeriod
        self.calibrationScaledLower = cbSL
        self.calibrationScaledUpper = cbSU
        self.calibrationAbsLower = cbAL
        self.calibrationAbsUpper = cbAU
        self.ch = ch
        self.MAP = MAP
        self.values_filtered = values_filtered 
        #print(tm, values, samplePeriod, cbSL, cbSU, cbAL, cbAU)
        
        
    def __eq__(self, x:WaveSequence) -> bool:
        return self.timestamp == x.timestamp
    def __lt__(self, x:WaveSequence) -> bool:
        return self.timestamp < x.timestamp
    def __ge__(self, x:WaveSequence) -> bool:
        return not self.__lt__(x)
    def __len__(self) -> int:
        return len(self.values)
    
    
    def copy_wave(self, only_wave:bool=False) -> WaveSequence:
        """
        Create a copy of this WaveSequence.
        """
        new_ws = WaveSequence(tm = copy.copy(self.timestamp),
                            values = np.copy(self.values),
                            samplePeriod = copy.copy(self.samplePeriod),
                            cbSL = copy.copy(self.calibrationScaledLower),
                            cbSU = copy.copy(self.calibrationScaledUpper) , 
                            cbAL = copy.copy(self.calibrationAbsLower), 
                            cbAU = copy.copy(self.calibrationAbsUpper),
                            ch = copy.copy(self.ch))
        if only_wave:
            return new_ws
        
        if not self.MAP is None:
            new_ws.MAP = np.copy(self.MAP)
        if not self.values_filtered is None:
            new_ws.values_filtered = np.copy(self.values_filtered)

        return new_ws


    def size(self) -> int:
        """
        Returns the wave length in number of samples.
        """
        return self.values.size
        
        
    def period(self) -> timedelta:
        """
        Returns the wave length in milliseconds as a time.time object.
        """
        return timedelta(milliseconds=self.values.size * self.samplePeriod)


    def calculate_MAP(self, diaPeaks:np.ndarray) -> None:
        """
        Calculates the MAP values for this WaveSequence. Store it in the object
        for later retrieval.
        """
        N = 1 #Number of ABP cycles used to estimate the MAP.
        
        self.MAP = np.zeros(self.values.size, dtype = np.float16)
        if diaPeaks.size < 2:
            return
        
        ABP = self.real_values()
        for i in range(diaPeaks.size-1):
            FirstPeak = np.maximum(0,i-N)
            LastPeak = np.minimum(diaPeaks.size-1,i+N+1)
            meanABP = np.mean(ABP[diaPeaks[FirstPeak]:diaPeaks[LastPeak]])
            
            self.MAP[diaPeaks[i]:diaPeaks[i+1]] = meanABP

        #MAP value before first peak = MAP in the first cycle
        self.MAP[0:diaPeaks[0]] = self.MAP[diaPeaks[0]]
        #MAP value after last peak = MAP in the last cycle
        self.MAP[diaPeaks[-1]:] = self.MAP[diaPeaks[-1]-1]


    def filter(self, sos, filter_MAP:bool) -> None:
        if filter_MAP:
            self.MAP = sosfiltfilt(sos, self.MAP)
        else:
            self.values_filtered = sosfiltfilt(sos, self.values)
        
        
    def get_factor(self) -> float:
        """
        Return the linear scale factor of the calibration parameters.
        """
        return float(self.calibrationScaledUpper - self.calibrationScaledLower) / float(self.calibrationAbsUpper - self.calibrationAbsLower)
        
        
    def same_calibration(self, x:WaveSequence) -> bool:
        """
        Compare this WaveSequence with another one (x) and returns true if
        both have the same calibration parameters. Since it is possible to
        specify the same mapping between raw values and actual values in
        multiple ways (it is a linear mapping requiring only two parameters,
        but the number of calibration parameters are four).
        """
        return (self.get_factor() == x.get_factor() and
               (-float(self.calibrationScaledLower/self.get_factor()) + self.calibrationAbsLower) ==
               (-float(x.calibrationScaledLower/x.get_factor()) + x.calibrationAbsLower))
    

    def real_values(self, get_what:str='values') -> np.ndarray:
        """
        Return a numpy.array of all the sampled values in the real format.
        """
        lower = self.calibrationScaledLower
        offset = self.calibrationAbsLower
        factor = self.get_factor()
        if get_what == 'values':
            return (self.values - lower) / factor + offset
        
        if self.values_filtered is None:
            raise RuntimeError("No filtered values in this WaveSequence")
        
        return (self.values_filtered - lower) / factor + offset
        
        
    def merge(self, x:WaveSequence) -> bool:
        """
        Try to merge this WaveSequence with another one (x) after,
        but only if they belong to the same channel
        Returns true if successful, otherwise false.
        
        First it checks so that no gap is present between the two WaveSequences.
        Then the calibrations are the same.
        """
        if self.ch != x.ch:
            return False
            
        if self >= x:
            return False
   
        if self.timestamp + self.period() != x.timestamp:
            #print("not continuous", self.timestamp, self.timestamp + milliseconds, self.values.size, x.timestamp, x.timestamp - self.timestamp - milliseconds, )
            return False
    
        if not self.same_calibration(x):
            #print("change in calibration")
            return False
        
        self.values = np.concatenate((self.values, x.values))
        
        if not self.MAP is None and not x.MAP is None:
            self.MAP = np.concatenate((self.MAP, x.MAP))
        
        if not self.values_filtered is None and not x.values_filtered is None:
            self.values_filtered = np.concatenate((self.values_filtered, x.values_filtered))
        
        return True
    
    
    def slice(self, start:datetime, stop:datetime) -> None:
        """
        Removes data outside [start, stop] interval
        """
        if not start or start < self.timestamp:
            start = self.timestamp
        if not stop or stop > self.timestamp + self.period():
            stop = self.timestamp + self.period()
        if start > stop:
            self.values = np.array([])

            if hasattr(self,"MAP"):
                self.MAP = np.array([])
            self.timestamp = None
            return

        s = int((start - self.timestamp).total_seconds() * 1000 / self.samplePeriod)
        p = int((stop - start).total_seconds() * 1000 / self.samplePeriod)
        self.values = self.values[s:s+p]

        if not self.MAP is None:
            self.MAP = self.MAP[s:s+p]
        
        if not self.values_filtered is None:
            self.values_filtered = self.values_filtered[s:s+p]
 
        self.timestamp = start
    
    
    @staticmethod
    def Convert(line:str) -> WaveSequence:
        """
        Convert one line from Antoines dump from Philips Datawarehouse.
        """
        arr = line.strip().split(";")
        return WaveSequence(datetime.fromisoformat(arr[0][1:-1]),
                            np.array(convert_values(arr[2][1:-1]), np.uint16),
                            float(arr[10][1:-1].replace(",", ".")),
                            int(arr[14][1:-1]), int(arr[15][1:-1]),
                            float(arr[16][1:-1].replace(",", ".")),
                            float(arr[17][1:-1].replace(",", ".")))


class WaveList:
    """
    Contains a list of WaveSequence objects for a single patient and signal type.
    If there are gaps in the sampled data, there will be non-connecting
    WaveSequences. However, we try to create as large WaveSequences as possible
    by trying to merge all WaveSequences.
    """
    def __init__(self):
        self.wl = []
        self.samplePeriod = False
    def __len__(self):
        return len(self.wl)
    def __iadd__(self, x):
        if self.samplePeriod and x.samplePeriod:
            if self.samplePeriod != x.samplePeriod:
                print("samplePeriod mismatch!", self.samplePeriod, x.samplePeriod)
                raise RuntimeError
        if x.samplePeriod:
            self.samplePeriod = x.samplePeriod
        self.wl.extend(x.wl)
        self.sort_waves()
        self.remove_overlap()
        self.merge_waves()
        return self
        
    
    def copy_wavelist(self) -> WaveList:
        """
        Create a copy of this WaveList.
        """
        newwl = WaveList()
        for ws in self.wl:
            newwl.wl.append(ws.copy_wave())
        newwl.samplePeriod = self.samplePeriod
        return newwl
        
        
    def size(self) -> int:
        """
        Return the total number of samples in this WaveList.
        """
        return sum(map(lambda x: x.size(), self.wl))
    
    
    def add_waves(self, w:WaveSequence) -> None:
        """
        Add a WaveSequence to the WaveList.
        """
        self.wl.append(w)
        self.samplePeriod = self.wl[0].samplePeriod
    
    
    def merge_waves(self) -> None:
        """
        Try to merge all WaveSequence objects in the WaveList.
        """
        #print("merging start", file=sys.stderr, flush=True)
        i=0
        while i < len(self.wl)-1:
            if self.wl[i].merge(self.wl[i+1]):
                del self.wl[i+1]
                print(f"A merge happened at index {i}")
            else:
                i += 1
    
    
    def slice(self, start:datetime, stop:datetime) -> None:
        """
        Remove data outside the time interval [start, stop].
        """
        i=0
        while i < len(self.wl):
            self.wl[i].slice(start,stop)
            if self.wl[i].size():
                i += 1
            else:
                del self.wl[i]


    def remove_segment(self, start:datetime, stop:datetime) -> WaveList:
        """
        Remove data within the time interval [start, stop].

        Returns a WaveList over the removed segments.
        """
        removed_waves = WaveList()
        
        if stop < start:
            return removed_waves
        
        i=0
        while i < len(self.wl):
            ws = self.wl[i]
            if ws.timestamp + ws.period() < start:
                # This WaveSequence is entirely before the segment to be removed
                # So just keep it and move on.
                i += 1
                continue
            
            if stop <= ws.timestamp:
                # Assuming no overlapping WaveSequences, we already processed
                # all necessary WaveSequences.
                return removed_waves
            
            if start < ws.timestamp:
                start = ws.timestamp
            if start <= ws.timestamp and stop >= ws.timestamp + ws.period():
                # The entire WaveSequence will be removed
                removed_waves.add_waves(ws.copy_wave(only_wave=True))
                del self.wl[i]
                continue

            # Here we know that a part of the current WaveSequence will be removed.

            removeWave = ws.copy_wave(only_wave=True)
            if start == ws.timestamp:
                # The beginning of the WaveSequence will be removed
                self.wl[i].slice(stop, None)
                removeWave.slice(None, stop)
            elif stop >= ws.timestamp + ws.period():
                # The end of the WaveSequence will be removed
                self.wl[i].slice(None, start)
                removeWave.slice(start, None)
            else:
                # The middle of the WaveSequence will be removed
                secondWave = ws.copy_wave()
                self.wl[i].slice(None, start)
                removeWave.slice(start, stop)
                secondWave.slice(stop, None)
                self.wl.insert(i+1, secondWave)
            
            removed_waves.add_waves(removeWave)
            i += 1

        return removed_waves
    
        
    def sort_waves(self) -> None:
        """
        Sort the WaveSequences in the list based on channel and starting timestamp.
        """
        self.wl = sorted(self.wl, key=lambda x: (x.ch or '', x.timestamp))
        print(f"DEBUG: Before sorting loop. Channels present: {[w.ch for w in self.wl]}")
        
        i = 0
        while i < len(self.wl) - 1:
            # Only drop duplicate timestamps if they are from the SAME channel
            if (self.wl[i].timestamp == self.wl[i+1].timestamp and 
                self.wl[i].ch == self.wl[i+1].ch):
                del self.wl[i]
            else:
                i += 1

        print(f"DEBUG: After sorting loop. Channels surviving: {[w.ch for w in self.wl]}")
                
                
    def reset_timestamps(self) -> timedelta:
        """
        Change all timestamps to relative timestamps. I.e., find the first
        timestamp and change it to 1970-01-01 00:00:00.000. Change all other
        timestamps accordingly.
        
        Returns the timedelta used.
        """
        self.sort_waves()
        delta = self.wl[0].timestamp - datetime(1970, 1, 1)
        for w in self.wl:
            w.timestamp += delta
        return delta
        
        
    def calculate_MAP(self,
                      find_peaks_function:Callable[[list[np.ndarray]], tuple[np.ndarray, np.ndarray]]
                      ) -> None:
        """
        Add MAP calculations for all WaveSequences in the list.
        
        Argument find_peaks_function must be a function that takes a numpy.array
        of ABP values as input and returns two lists of indices.  The first list
        is the indices of the diastolic peaks and the second is the systolic
        peaks.
        """
        for wl in self.wl:
            diaPeaks,_ = find_peaks_function(wl.real_values())
            wl.calculate_MAP(diaPeaks)


    def filter(self, sos, filter_MAP:bool=False) -> None:
        """
        Apply a linear filter (FIR/IIR) on the stored values. Either the
        waveform values of the calculated MAP values. The latter requires
        that the MAP values have been calculated.
        """
        for wl in self.wl:
            wl.filter(sos, filter_MAP)
            
            
    def get_MAP(self, t:datetime) -> float|bool:
        """
        Get the MAP value at time t. If no value are available at time t,
        returns False.
        """
        for wl in self.wl:
            if t >= wl.timestamp and t < wl.timestamp + wl.period():
                s = int((t - wl.timestamp).total_seconds() * 1000 / self.samplePeriod)
                return wl.MAP[s].astype(np.float64)

        return False
    

    def get_MAPs(self,
                 t0:datetime,
                 t1:datetime
                 ) -> tuple[np.ndarray]|bool:
        """
        Return an array of MAP values between timestamp t0 and t1.
        If gaps exists between t0 and t1, return False.
        """
        if t1 <= t0:
            print("t1 <= t0 is not possible!")
            raise RuntimeError
        
        for wl in self.wl:
            if t0 >= wl.timestamp and t0 < wl.timestamp + wl.period():
                if t1 > wl.timestamp + wl.period():
                    return False
                s0 = int((t0 - wl.timestamp).total_seconds() * 1000 / self.samplePeriod)
                s1 = int((t1 - wl.timestamp).total_seconds() * 1000 / self.samplePeriod)
                return wl.MAP[s0:s1].astype(np.float64)

        return False

    
    def get_FilledMAPs(self, gap_length:int|None=None) -> WaveList:
        """
        Return a WaveList of WaveSequences with MAP values, where gaps have been filled
        with linear interpolation. It requires that MAP is calculated.

        gap_length is in seconds and indicate how long gaps should be filled.
        """
        if not gap_length:
            return self.copy_wavelist()
        gaplength = timedelta(seconds=gap_length)

        wl = WaveList()
        i=0
        #print("start filling small MAP gaps", file=sys.stderr, flush=True)
        while i < len(self.wl)-1:
            ws1 = self.wl[i]
            ws2 = self.wl[i+1]
            gap = ws2.timestamp - ws1.timestamp - ws1.period()
            newws = ws1.copy_wave()
            if gap <= gaplength:
                #print("found short gap %s" % (repr(gap),), file=sys.stderr, flush=True)
                numvalues = int(gap.total_seconds()*1000/self.samplePeriod)
                #newvalues = np.interp(range(numvalues), [0, numvalues-1], [ws1.MAP[-1], ws2.MAP[0]])
                newvalues = np.linspace(ws1.MAP[-1], ws2.MAP[0], numvalues)
                newws.MAP = np.concatenate((newws.MAP, newvalues))
                newws.values = np.concatenate((newws.values, newvalues)) # XXX: Not correct! Need to use calibration
                newws.values_filtered = None
                
            wl.add_waves(newws)
            i += 1
        
        # Add the last WaveSequence as is.
        newws = self.wl[-1].copy_wave()
        newws.values_filtered = None
        wl.add_waves(newws)
        wl.merge_waves()
        return wl
    

    def extract_data(self,
                     fromtime:datetime=datetime.min,
                     totime:datetime=datetime.max,
                     get_what:str='values'
                     ) -> np.ndarray:
        """
        Return the ABP data between [fromtime, totime]. fromtime and totime
        are time.time objects.
        
        If get_what = 'values', return unfiltered ABP data.
        If get_what = 'values_filtered', return filtered ABP data.
        If get_what = 'MAP', return MAP data instead of ABP data.
        
        Note: If gaps are present in the WaveList, only the first part will
        be returned.
        
        Returns a tuple of two numpy.array. The first one is time stamps in
        milliseconds where time=0 is the first sample. The second one is the
        ABP or MAP data.
        """

        # If stop time is before start time.
        if  totime <= fromtime:
            print("totime < fromtime")
            raise RuntimeError

        # Iterate through the wave list to find the right WaveSequence.
        for ws in self.wl:
            if fromtime > ws.timestamp + ws.period():
                continue

            if fromtime <= ws.timestamp:
                fromtime = ws.timestamp
            if totime >= ws.timestamp + ws.period():
                totime = ws.timestamp + ws.period()
            
            if fromtime >= totime:
                # The extracted data is entirely outside any WaveSequence.
                break
                
            # Start/stop sample
            s = int((fromtime - ws.timestamp).total_seconds() * 1000 / self.samplePeriod)
            p = int((totime - ws.timestamp).total_seconds() * 1000 / self.samplePeriod)
            
            if get_what == 'MAP':
                return ws.MAP[s:p].astype(np.float64)
            return ws.real_values(get_what)[s:p].astype(np.float64)

        return np.array([])
    
    
    def extract_actual(self, get_what:str='values') -> tuple[np.ndarray, np.ndarray]:
        """
        Return all the ABP data as two np.array:s. One with actual timestamps and
        one with the values (either ABP or MAP values).
        
        If get_what = 'MAP', return MAP data instead of ABP data.
        
        Returns a tuple of two numpy.array. The first one is time stamps
        using np.datetime64. The second one is the ABP or MAP data.
        """
        X = np.array([], dtype='datetime64')
        Y = np.array([])
        
        #Iterate through the wave sequence.
        for wl in self.wl:
            Xtemp = np.arange(len(wl.values)) * self.samplePeriod * 1000
            Xtemp = np.array(Xtemp, dtype='timedelta64[us]')
            #print(wl.timestamp)
            Xtemp = Xtemp + np.datetime64(wl.timestamp)

            if get_what == 'MAP':
                Ytemp = wl.MAP
            else:
                Ytemp = wl.real_values(get_what)

            X = np.concatenate((X, Xtemp))
            Y = np.concatenate((Y, Ytemp))

        return (X,Y.astype(np.float64))
    
    
    def remove_short(self, mintime:int=15) -> WaveList:
        """
        Removes short WaveSequences, mintime specified in seconds.
        """
        removed_waves = WaveList()
        i = 0
        while i < len(self.wl):
            if self.wl[i].period() < timedelta(seconds = mintime):
                removed_waves.add_waves(self.wl[i].copy_wave(only_wave=True))
                del self.wl[i]
            else:
                i += 1
        return removed_waves
    

    def remove_empty(self) -> None:
        """
        Remove entries where the WaveSequence timestamp is None or no data is present.
        """
        i = 0
        while i < len(self.wl):
            if self.wl[i].timestamp == None or len(self.wl[i]) == 0:
                del self.wl[i]
            else:
                i+=1
    
    
    def remove_overlap(self) -> None:
        """
        Check all WaveSequence objects in the list for overlap within the same channel.
        """
        self.sort_waves()
        i = 0
        while i < len(self.wl) - 1:
            if self.wl[i].ch == self.wl[i+1].ch:
                if self.wl[i+1].timestamp < self.wl[i].timestamp + self.wl[i].period():
                    self.wl[i+1].slice(self.wl[i].timestamp + self.wl[i].period(), False)
                    if self.wl[i+1].timestamp is None:
                        del self.wl[i+1]
                    else:
                        i += 1
                else:
                    i += 1
            else:
                i += 1

    '''
    def fill_gaps(self) -> None:
        """
        Should not be used
        """
        raise NotImplementedError
        i=0
        print("start filling small gaps", file=sys.stderr, flush=True)
        while i < len(self.wl)-1:
            ws1 = self.wl[i]
            ws2 = self.wl[i+1]
            gap = ws2.timestamp - ws1.timestamp - ws1.period()
            if gap > timedelta(seconds=0) and gap <= timedelta(seconds=180) and ws1.same_calibration(ws2):
                #print("found short gap %s" % (repr(gap),), file=sys.stderr, flush=True)
                newws = WaveSequence(ws1)
                newws.timestamp = ws1.timestamp + ws1.period()
                numvalues = int(gap.total_seconds()*1000/self.samplePeriod)
                start_value = sum(ws1.values[-640:])/640.0
                stop_value = sum(ws2.values[:640])/640.0
                newws.values = np.array(list(map(lambda x: int(start_value + ((stop_value-start_value)*x)/numvalues), range(numvalues))))
                self.wl.insert(i+1, newws)
                i=i+1
            i=i+1
        self.merge_waves()
    '''    

    def save(self, filename:str|None=None) -> None|list:
        """
        Save this WaveList to file.
        """
        ds = list(map(lambda w: (w.timestamp, w.values, w.samplePeriod,
                                 w.calibrationScaledLower,
                                 w.calibrationScaledUpper,
                                 w.calibrationAbsLower,
                                 w.calibrationAbsUpper, w.ch, w.MAP),
                                        self.wl))
        ds = [ds, self.samplePeriod]
        if not filename:
            return ds
        
        f = open(filename, 'wb')
        pickle.dump(ds, f)
        f.close()
        
        
    def load(self, filename:str|list) -> None:
        """
        Load this WaveList from file.
        """
        if type(filename) is str:
            #print("Loads" + filename)
            f = open(filename, 'rb')
            ds = pickle.load(f)
            f.close()
        else:
            ds = filename
        
        self.samplePeriod = ds[1]
        for w in ds[0]:
            ch = None
            if len(w) == 9:
                ch = w[8] # type: ignore
            self.wl.append(WaveSequence(w[0], w[1], w[2], w[3], # type: ignore
                                        w[4], w[5], w[6], w[7], ch)) # type: ignore
            
        self.sort_waves()

    
    def print_gaps(self, file:IO=sys.stdout) -> None:
        """
        Print all sequence lengths and gap lengths for data quality check.
        """
        if len(self.wl) == 0:
            return
        prevtime = self.wl[0].timestamp + self.wl[0].period()
        print("DATA", self.wl[0].period(), "FROM", self.wl[0].timestamp,
              "TO", self.wl[0].timestamp + self.wl[0].period(), file=file)
        for ws in self.wl[1:]:
            gap = ws.timestamp - prevtime
            if gap:
                print("gap ", gap, " from", prevtime,
                      "to", ws.timestamp, file=file)
            print("DATA", ws.period(), " FROM", ws.timestamp,
                  "TO", ws.timestamp + ws.period(), file=file)
            prevtime = ws.timestamp + ws.period()
    
    
    def print_calibrations(self, file:IO=sys.stdout) -> None:
        """
        Print all calibration parameters used in the WaveList.
        """
        cbSL = cbSU = cbAL = cbAU = None
        for ws in self.wl:
            if (ws.calibrationScaledLower != cbSL or
                ws.calibrationScaledUpper != cbSU or
                ws.calibrationAbsLower != cbAL or
                ws.calibrationAbsUpper != cbAU):
                cbSL = ws.calibrationScaledLower
                cbSU = ws.calibrationScaledUpper
                cbAL = ws.calibrationAbsLower
                cbAU = ws.calibrationAbsUpper
                ch = ws.ch
                print("calibration params:", cbSL, cbSU, cbAL, cbAU, ch, ws.timestamp, file=file)
        
        
    def print_statistics(self, file:IO=sys.stdout) -> None:
        """
        Print statistical data about the WaveList data for data quality check.
        """
        print("num sequences", len(self.wl), file=file)
        if len(self.wl) == 0:
            return
        print("longest sequence", max(map(lambda x: x.values.size, self.wl)), file=file)
        print("shortest sequence", min(map(lambda x: x.values.size, self.wl)), file=file)
        print("start time", self.wl[0].timestamp, file=file)
        print("stop time ", self.wl[-1].timestamp + self.wl[-1].period(), file=file)
        tot_time = self.wl[-1].timestamp + self.wl[-1].period() - self.wl[0].timestamp
        tot_sample_time = timedelta(milliseconds=sum(map(lambda x: x.values.size, self.wl)) * self.samplePeriod)
        print("total time", tot_time, file=file)
        print("total sample time", tot_sample_time, file=file)
        print("total missing samples time", tot_time - tot_sample_time, file=file)