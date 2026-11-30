"""
Helper files to all data from a patient.

Keeps both WaveList and Hypoperiods.

This is file is only used for import from other python scripts.
"""

from Wave_v2 import WaveList, Hypoperiods
import gzip, pickle


class PatientData:
    """
    Place holder for all data from one patient.
    At the moment only the WaveList and Hypoperiods.
    """
    
    def __init__(self, waves=None, periods=None, removed_waves=None):
        self.waves = waves
        self.periods = periods
        self.removed_waves = removed_waves


    def save(self, filename=None):
        """
        Save the patient data to file. If no filename is provided, return the
        data structure to be saved.
        """
        ds = [self.waves.save(), None, None]
        if self.periods:
            ds[1] = self.periods.save()
        if self.removed_waves:
            ds[2] = self.removed_waves.save()
        
        if not filename:
            return ds
        
        if filename.endswith('.bz'):
            import bz2
            f = bz2.open(filename, 'wb')
        elif filename.endswith('.gz'):
            f = gzip.open(filename, 'wb', compresslevel=1)
        else:
            f = open(filename, 'wb')
        pickle.dump(ds, f)
        f.close()
        
        
    def load(self, filename):
        """
        Load the Hypoperiods from file. If no filename is provided, assume it
        is a data structure to be loaded instead.
        """
        if type(filename) is str:
            if filename.endswith('.bz'):
                import bz2
                f = bz2.open(filename, 'rb')
            elif filename.endswith('.gz'):
                f = gzip.open(filename, 'rb')
            else:
                f = open(filename, 'rb')
            ds = pickle.load(f)
            f.close()
        else:
            ds = filename
            
        self.waves = WaveList()
        self.waves.load(ds[0])
        
        if ds[1]:
            self.periods = Hypoperiods()
            self.periods.load(ds[1])
        
        if ds[2]:
            self.removed_waves = WaveList()
            self.removed_waves.load(ds[2])