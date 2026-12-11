from abc import ABC, ABCMeta, abstractmethod

class Constraints(ABC):

    @abstractmethod
    def evaluate_h(self, x):
        pass

    @abstractmethod
    def evaluate_g(self, x):
        pass

    def is_satisfy_h(self, x):
        raise NotImplementedError

    def is_satisfy_g(self, x):
        raise NotImplementedError

    def is_satisfy_cons(self, x):
        raise NotImplementedError
